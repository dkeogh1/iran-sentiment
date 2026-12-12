#!/usr/bin/env bash
# ANTHROPIC_API_KEY from .env -> Secret iran-sentiment/iran-sentiment-env
# (only teacher-check needs it). Values are parsed with python-dotenv so the
# pod sees exactly what the venv sees (quotes stripped). kubectl's stderr is
# hidden on the Secret's apply and key listing: a failed apply of a Secret
# prints the patch, value included.
set +x   # a trace would print the key this script handles
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kubectl create namespace iran-sentiment --dry-run=client -o yaml | kubectl apply -f -
if ! "$REPO/.venv/bin/python" - "$REPO/.env" <<'PY' | kubectl apply -f - 2>/dev/null; then
import json, sys
from dotenv import dotenv_values
vals = {k: v for k, v in dotenv_values(sys.argv[1]).items() if v is not None and k == "ANTHROPIC_API_KEY"}
print(json.dumps({"apiVersion": "v1", "kind": "Secret",
                  "metadata": {"name": "iran-sentiment-env", "namespace": "iran-sentiment"},
                  "type": "Opaque", "stringData": vals}))
PY
  echo "secrets.sh: the apply of Secret iran-sentiment-env failed; kubectl's error is hidden on purpose (a failed apply prints the value)" >&2
  exit 1
fi
kubectl -n iran-sentiment get secret iran-sentiment-env -o json 2>/dev/null | jq -r '.data // {} | keys[]' || {
  echo "secrets.sh: listing the keys of Secret iran-sentiment-env failed; kubectl's error is hidden on purpose" >&2
  exit 1
}
