#!/usr/bin/env bash
# Run one experiment Job and follow its log.
#   run-now.sh teacher-check | distill | local-llm | score-distilled
# quant comes first: the Job starts only when homelab-infra's bin/quant-quiet.sh --job
# says quant has nothing running or due within the Job's activeDeadlineSeconds (the
# global rule for a heavy or GPU Job on dkbl2). Exit 3: refused, or quant could not be read.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NS=iran-sentiment
WHAT="${1:?usage: run-now.sh <name of a dir under k8s/jobs/>}"
[ -d "$REPO/k8s/jobs/$WHAT" ] || { echo "unknown job: $WHAT" >&2; exit 2; }
JOB="iran-$WHAT"
QUIET="$HOME/repos/homelab-infra/bin/quant-quiet.sh"
[ -x "$QUIET" ] || { echo "[run-now] refused: $QUIET is missing, so quant's windows cannot be checked" >&2; exit 3; }
RENDERED="$(mktemp)"; trap 'rm -f "$RENDERED"' EXIT
kubectl kustomize "$REPO/k8s/jobs/$WHAT" > "$RENDERED"
if ! "$QUIET" --job "$RENDERED"; then
    echo "[run-now] refused: quant comes first (quant-quiet.sh --job: busy, or cannot tell)" >&2
    exit 3
fi
kubectl -n $NS delete job "$JOB" --ignore-not-found --wait=true
kubectl apply -f "$RENDERED"
echo "[run-now] job/$JOB -- waiting for the pod"
for _ in $(seq 1 90); do
    POD="$(kubectl -n $NS get pod -l job-name="$JOB" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
    [ -n "$POD" ] && break; sleep 2
done
[ -n "${POD:-}" ] || { echo "[run-now] no pod appeared; kubectl -n $NS describe job/$JOB" >&2; exit 1; }
kubectl -n $NS wait --for=condition=Ready "pod/$POD" --timeout=900s >/dev/null 2>&1 || true
kubectl -n $NS logs -f "pod/$POD" || true
kubectl -n $NS wait --for=condition=complete "job/$JOB" --timeout=10s >/dev/null 2>&1 \
    && { echo "[run-now] job/$JOB COMPLETE"; exit 0; }
echo "[run-now] job/$JOB did not report Complete:"; kubectl -n $NS get "job/$JOB" -o wide; exit 1
