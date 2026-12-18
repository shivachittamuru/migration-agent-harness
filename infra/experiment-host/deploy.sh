#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ( "$1" != foundry && "$1" != host ) ]]; then
  echo 'Usage: bash infra/experiment-host/deploy.sh foundry|host' >&2
  exit 2
fi
: "${AZURE_SUBSCRIPTION_ID:?Set AZURE_SUBSCRIPTION_ID}"
: "${AZURE_RESOURCE_GROUP:?Set AZURE_RESOURCE_GROUP}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

if [[ "$1" == foundry ]]; then
  : "${AZURE_USER_PRINCIPAL_ID:?Set AZURE_USER_PRINCIPAL_ID}"
  az deployment group create --name migration-foundry-openai \
    --subscription "$AZURE_SUBSCRIPTION_ID" --resource-group "$AZURE_RESOURCE_GROUP" \
    --template-file infra/experiment-host/foundry.bicep \
    --parameters userPrincipalId="$AZURE_USER_PRINCIPAL_ID"
else
  : "${SSH_PUBLIC_KEY_FILE:?Set SSH_PUBLIC_KEY_FILE}"
  if [[ -n "${SSH_SOURCE_CIDR:-}" ]]; then
    python3 -c 'import ipaddress,sys; n=ipaddress.ip_network(sys.argv[1],strict=False); assert n.version == 4 and n.prefixlen >= 24 and n.is_global, "Use a specific public IPv4 CIDR, /24 or narrower"' "$SSH_SOURCE_CIDR"
  fi
  account="$(az deployment group show --name migration-foundry-openai \
    --subscription "$AZURE_SUBSCRIPTION_ID" --resource-group "$AZURE_RESOURCE_GROUP" \
    --query properties.outputs.accountName.value -o tsv)"
  existing="$(az vm list --subscription "$AZURE_SUBSCRIPTION_ID" --resource-group "$AZURE_RESOURCE_GROUP" \
    --query "[?name=='migration-host'] | length(@)" -o tsv)"
  reuse=false
  if [[ "$existing" == 1 ]]; then
    reuse=true
  fi
  TMPDIR="${TMPDIR:-$(python3 -c 'import tempfile; print(tempfile.gettempdir())')}"
  bundle="$(mktemp "$TMPDIR/migration-overlay.XXXXXX")"
  trap 'rm -f "$bundle"' EXIT
  tar --no-xattrs -czf "$bundle" .gitignore sanka-migration/scripts/run_native.py \
    sanka-migration/src/sanka_harness/inference_broker.py \
    sanka-migration/src/sanka_harness/copilot_native.py \
    sanka-migration/tests/test_inference_broker.py \
    sanka-migration/tests/test_copilot_native.py
  az deployment group create --name migration-experiment-host \
    --subscription "$AZURE_SUBSCRIPTION_ID" --resource-group "$AZURE_RESOURCE_GROUP" \
    --template-file infra/experiment-host/host.bicep \
    --parameters reuseVm="$reuse" foundryAccountName="$account" sshPublicKey="$(cat "$SSH_PUBLIC_KEY_FILE")" \
    sshSourceCidr="${SSH_SOURCE_CIDR:-}" harnessOverlayBase64="$(base64 < "$bundle" | tr -d '\n')"
  result="$(az vm run-command invoke --name migration-host \
    --subscription "$AZURE_SUBSCRIPTION_ID" --resource-group "$AZURE_RESOURCE_GROUP" \
    --command-id RunShellScript --scripts "set -eu
cloud-init status --wait || test -f /var/lib/migration-harness/ready
printf '%s' '$(base64 < "$bundle" | tr -d '\n')' | base64 --decode | runuser -u azureuser -- tar -xzf - -C /home/azureuser/migration-agent-harness
runuser -u azureuser -- bash -lc 'set -euo pipefail
cd /home/azureuser/migration-agent-harness
uv add --no-sync opentelemetry-sdk==1.45.2
uv sync --frozen --python 3.12
uv run --frozen python sanka-migration/scripts/run_native.py'
echo MIGRATION_HOST_UPDATED" --query 'value[].message' -o tsv)"
  printf '%s\n' "$result"
  if ! grep -Fxq MIGRATION_HOST_UPDATED <<< "$result"; then
    echo 'Remote harness update failed; inspect Run Command output above.' >&2
    exit 1
  fi
fi
