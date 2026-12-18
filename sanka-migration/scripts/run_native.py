"""Qualify the native sandbox by default; generation and evaluation are opt-in."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / "sanka-migration"
sys.path.insert(0, str(LANE / "src"))


async def main() -> int:
    from azure.identity import AzureCliCredential, ManagedIdentityCredential
    from sanka_harness import Pilot, RunPolicy, SankaEnvironment, prepare_run
    from sanka_harness.contracts import digest_files, sha
    from sanka_harness.copilot_native import (
        PROTOCOL_VERSION,
        RUNTIME_VERSION,
        SDK_VERSION,
        migrate_native,
    )
    from sanka_harness.evaluator import evaluate_candidate
    from sanka_harness.inference_broker import foundry_messages, foundry_responses
    from sanka_harness.observability import Observability
    from sanka_harness.sandbox import POLICY_FLAGS, DockerWorkspace, image_id

    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openai", "anthropic"),
                        default=os.environ.get("FOUNDRY_PROVIDER", "openai"))
    parser.add_argument("--model", default=os.environ.get("FOUNDRY_MODEL"))
    parser.add_argument("--auth", choices=("managed-identity", "azure-cli"),
                        default="managed-identity")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--live", action="store_true", help="Authorize one paid generation attempt")
    parser.add_argument("--evaluate", action="store_true", help="Independently grade the frozen candidate")
    args = parser.parse_args()
    if args.evaluate and not args.live:
        parser.error("--evaluate requires --live")
    model = args.model or ("gpt-5.4" if args.provider == "openai" else "claude-opus-5-5")
    policy = RunPolicy(model=model, requested_reasoning_effort=args.reasoning_effort)
    pilot = Pilot.load(LANE / "benchmarks/pilot-v1.json")
    task = pilot.task()
    env = SankaEnvironment.discover(pilot, policy)
    identity, patch = env.verify()
    env.check_docker()
    source = env.source(task)
    image = image_id()
    with DockerWorkspace(image, source) as workspace:
        workspace.exec("python", "manage.py", "test", "--noinput", timeout=policy.command_seconds)
        if workspace.stop_and_export(policy) != source:
            raise RuntimeError("Qualification changed the original fixture")
    print(json.dumps({"qualified": True, "provider": args.provider, "model": policy.model,
                      "image": image, "source_digest": task.source_digest, "live": args.live}))
    if not args.live:
        return 0

    endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"]
    route = (foundry_responses if args.provider == "openai" else foundry_messages)(endpoint)
    scope = ("https://cognitiveservices.azure.com/.default" if args.provider == "openai"
             else "https://ai.azure.com/.default")
    credential = ManagedIdentityCredential() if args.auth == "managed-identity" else AzureCliCredential()
    obs = Observability()
    try:
        async def token():
            return (await asyncio.to_thread(credential.get_token, scope)).token

        await token()
        revision = (await asyncio.to_thread(
            subprocess.check_output, ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)).strip()
        run = prepare_run(ROOT / "artifacts/sanka-migration/native", pilot=pilot, task=task,
                          source=source, policy=policy, architecture=f"copilot-native-{args.provider}",
                          revision=revision, evaluator_identity=identity, environment_patch=patch,
                          runtime_config={
                              "provider": args.provider, "provider_route": route,
                              "wire_api": "responses" if args.provider == "openai" else "messages",
                              "sdk": SDK_VERSION, "linux_runtime": RUNTIME_VERSION,
                              "protocol": PROTOCOL_VERSION, "image": image,
                              "docker_flags": list(POLICY_FLAGS), "cloud_traces": False,
                              "adapter_source_digest": digest_files({
                                  p.name: p.read_bytes() for p in (LANE / "src/sanka_harness").glob("*.py")
                              }),
                              "entrypoint_digest": sha(Path(__file__).read_bytes()),
                          })
        result = await obs.generate(run, partial(
            migrate_native, image=image, project_endpoint=endpoint, get_token=token,
            provider=args.provider, obs=obs), expected_stages=("execute",))
        print(json.dumps({"run": str(run.root), **result.record}, indent=2))
        generation_ok = result.record["execution_status"] == "COMPLETED"
        if args.evaluate and result.candidate is not None:
            grade = await asyncio.to_thread(
                evaluate_candidate, env, task, result.candidate, run.root,
                expected_identity=identity, generation_id=run.run_id)
            print(json.dumps(grade, indent=2))
            return 0 if generation_ok and grade["acceptance"] == "PASS" else 1
        return 0 if generation_ok else 1
    finally:
        obs.close()
        credential.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
