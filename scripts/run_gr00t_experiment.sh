#!/usr/bin/env bash
# Train on the completed 100-episode export and evaluate in Windows Isaac Sim.
# An explicit checkpoint path skips training and runs the same evaluation.
set -euo pipefail

OUTPUT="$(realpath -e -- "${1:?Usage: run_gr00t_experiment.sh OUTPUT [CHECKPOINT_DIR] [EVALUATE_CHECKPOINT]}")"
CHECKPOINTS="$(realpath -m -- "${2:-$HOME/t701-gr00t/checkpoints}")"
GR00T_REPO="$HOME/t701-gr00t/upstream"
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=18707
PYTHON="$GR00T_REPO/.venv/bin/python"

if [[ -n "${3:-}" ]]; then
    EVAL_CHECKPOINT="$(realpath -e -- "$3")"
else
    bash "$PROJECT/scripts/finetune_gr00t.sh" "$OUTPUT/lerobot-t701" "$CHECKPOINTS" "$GR00T_REPO"
    EVAL_CHECKPOINT="$CHECKPOINTS/checkpoint-2000"
fi

cd "$GR00T_REPO"
"$PYTHON" -u "$PROJECT/scripts/serve_gr00t_policy.py" "$EVAL_CHECKPOINT" --port "$PORT" \
    > "$OUTPUT/policy-server.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for ((i=0; i<180; i++)); do
    if ! kill -0 "$server" 2>/dev/null; then
        tail -n 30 "$OUTPUT/policy-server.log" >&2
        exit 1
    fi
    if curl --silent --fail --max-time 1 "http://127.0.0.1:$PORT/health"; then
        ready=1
        break
    fi
    sleep 2
done
if (( ! ready )); then
    echo "The policy server did not start. See $OUTPUT/policy-server.log" >&2
    exit 1
fi

cd "$OUTPUT"
WINDOWS_SHELL="$(command -v pwsh.exe || command -v powershell.exe)"
"$WINDOWS_SHELL" -NoProfile -File "$(wslpath -w "$PROJECT/scripts/run_gr00t_sim.ps1")" \
    -Mode Policy -Episodes 20 -PolicyPort "$PORT" -Output "$(wslpath -w "$OUTPUT")"

"$PYTHON" "$PROJECT/scripts/compare_gr00t_eval.py" "$OUTPUT"
