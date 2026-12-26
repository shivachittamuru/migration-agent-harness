"""Networkless Docker workspace and bounded, data-only archive handoff."""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import PurePosixPath
from typing import Self
from uuid import uuid4

from .contracts import TARGET_NAME, RunPolicy
from .workspace import safe_relative

IMAGE_TAG = "sanka-nb21:runtime-1.0.118"
UID = "65532:65532"
WORKSPACE = "/workspace"
VOLUME_OPTIONS = "size=32m,nr_inodes=4096,uid=65532,gid=65532,mode=0700"
POLICY_FLAGS = (
    "--network", "none", "--read-only", "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges", "--user", UID, "--pids-limit", "64",
    "--memory", "1g", "--memory-swap", "1g", "--cpus", "2", "--ipc", "none",
    "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,nr_inodes=8192,mode=1777",
    "--env", "BENCH_DB_PATH=/tmp/bench.sqlite3",
    "--log-driver", "none", "--no-healthcheck",
)


def _docker() -> str:
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Docker CLI is required")
    return docker


def _run(docker: str, *args: str, data: bytes | None = None, timeout: float = 20) -> bytes:
    result = subprocess.run([docker, *args], input=data, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        # Docker stderr can contain untrusted workspace metadata.
        raise RuntimeError(f"Docker {args[0]} failed (exit {result.returncode})")
    return result.stdout


def image_id() -> str:
    docker = _docker()
    endpoint = _run(docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}").decode().strip()
    if os.environ.get("DOCKER_HOST") or not endpoint.startswith(("npipe://", "unix://")):
        raise RuntimeError("Use a local Docker context without a DOCKER_HOST override")
    image = _run(docker, "image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", IMAGE_TAG).decode().strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64} linux/amd64", image):
        raise RuntimeError("Expected the pinned linux/amd64 coding image")
    return image.split()[0]


def source_archive(source: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, data in sorted(source.items()):
            safe_relative(name)
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return output.getvalue()


def inspect_export(data: bytes, source: dict[str, bytes], policy: RunPolicy) -> dict[str, bytes]:
    """Validate metadata and originals before anything is written to the host."""
    directories = {str(parent) for name in source for parent in PurePosixPath(name).parents}
    files: dict[str, bytes] = {}
    seen: set[str] = set()
    count = total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            name = member.name
            if name == "." and member.isdir() and not seen:
                seen.add(".")
                continue
            name = name.removeprefix("./")
            safe_relative(name)
            if name.casefold() in seen:
                raise ValueError("Duplicate archive entry")
            seen.add(name.casefold())
            if member.isdir() and name in directories:
                continue
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.sparse is not None:
                raise ValueError("Unexpected archive entry type")
            if name in source:
                if member.size != len(source[name]):
                    raise ValueError("Source size changed")
            else:
                count += 1
                total += member.size
                if not (TARGET_NAME.fullmatch(name) and 0 <= member.size <= policy.max_file_bytes
                        and count <= policy.max_target_files and total <= policy.max_total_bytes):
                    raise ValueError("Unexpected or oversized candidate file")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("Missing archive payload")
            payload = stream.read()
            if name in source and payload != source[name]:
                raise ValueError("Original source changed")
            files[name] = payload
    if not source.keys() <= files.keys():
        raise ValueError("Original source missing")
    return files


class DockerWorkspace:
    """A read-only keeper pins the tmpfs mount after the coding process is killed."""

    def __init__(self, image: str, source: dict[str, bytes]):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ValueError("Expected an immutable local image ID")
        self.docker = _docker()
        self.image = image
        self.source = source
        self.volume = f"nb21-{uuid4().hex}"
        self.worker = self.volume + "-work"
        self.keeper = self.volume + "-keep"
        self.created: list[str] = []
        self.volume_created = False
        self.staged = False

    def __enter__(self) -> Self:
        try:
            _run(self.docker, "volume", "create", "--driver", "local", "--opt", "type=tmpfs",
                 "--opt", "device=tmpfs", "--opt", f"o={VOLUME_OPTIONS}", self.volume)
            self.volume_created = True
            mount = f"type=volume,source={self.volume},target={WORKSPACE},volume-nocopy"
            for name, suffix in ((self.keeper, ",readonly"), (self.worker, "")):
                self.created.append(name)
                _run(self.docker, "run", "--detach", "--pull", "never", "--name", name,
                     *POLICY_FLAGS, "--mount", mount + suffix, self.image, "sleep", "infinity")
            self.exec("tar", "-xf", "-", "-C", WORKSPACE, data=source_archive(self.source))
            self.staged = True
            return self
        except BaseException:
            self.__exit__()
            raise

    def exec(self, *args: str, data: bytes | None = None, timeout: float = 20) -> bytes:
        return _run(self.docker, "exec", "-i", self.worker, *args, data=data, timeout=timeout)

    def stop_and_export(self, policy: RunPolicy) -> dict[str, bytes]:
        if not self.staged:
            raise RuntimeError("Workspace was not staged")
        self._stop_worker()
        # A sparse file must not expand into an unbounded host capture. Tar writes
        # to the keeper's bounded tmpfs first; stdout is emitted only on success.
        data = _run(self.docker, "exec", self.keeper, "sh", "-ec",
                    'ulimit -f 49152; tar --sparse -cf /tmp/export.tar -C /workspace .; cat /tmp/export.tar')
        try:
            return inspect_export(data, self.source, policy)

        except ValueError as exc:
            print(f"Export audit failed: {exc}", flush=True)

            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
                print("Exported workspace entries:")

                for i, member in enumerate(archive):
                    if i >= 100:
                        break

                    print(repr(member.name), member.size)

            raise

    def _stop_worker(self) -> None:
        if self.worker in self.created:
            _run(self.docker, "rm", "--force", self.worker)
            self.created.remove(self.worker)

    def __exit__(self, *_exc: object) -> None:
        errors: list[Exception] = []
        for name in reversed(self.created.copy()):
            try:
                # The start command may have failed before Docker created the container.
                names = _run(self.docker, "ps", "-a", "--filter", f"name=^/{name}$", "--format", "{{.Names}}")
                if name in names.decode().splitlines():
                    _run(self.docker, "rm", "--force", name)
                self.created.remove(name)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                errors.append(exc)
        if self.volume_created:
            try:
                _run(self.docker, "volume", "rm", self.volume)
                self.volume_created = False
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("Docker sandbox cleanup incomplete; check resources named " + self.volume) from errors[0]
