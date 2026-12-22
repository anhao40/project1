#!/usr/bin/env bash
# P5 Speculative Decoding one-shot runner for BayesDL T4 (B1 -> B3 -> B4 -> B5/B6 -> B7).
# Usage:
#   bash P5/run_p5.sh --dry-run
#   bash P5/run_p5.sh
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"

MODEL_ROOT=${MODEL_ROOT:-/root/bayes-tmp/models}
TARGET=${TARGET:-$MODEL_ROOT/qwen2.5-3b}
DRAFT=${DRAFT:-$MODEL_ROOT/qwen2.5-0.5b}
VENV_BIN=${VENV_BIN:-/root/bayes-tmp/venv/bin}
LOG_DIR=${LOG_DIR:-P5/logs}
GAMMA=${GAMMA:-"2 4 8"}
REPEAT=${REPEAT:-3}

DRY=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY=1
fi

if [ -d "$VENV_BIN" ]; then
  export PATH="$VENV_BIN:$PATH"
fi

say() { echo "[$(date +%H:%M:%S)] $*"; }
run() {
  say "RUN: $*"
  if [ "$DRY" = 0 ]; then "$@"; fi
}

mkdir -p "$LOG_DIR"

# ---------- B7: Environment snapshot ----------
say "== B7: Environment snapshot -> $LOG_DIR/env_snapshot.txt =="
if [ "$DRY" = 0 ]; then
  {
    echo "=== Timestamp ==="
    date -Is
    echo "=== Git HEAD ==="
    git rev-parse HEAD 2>/dev/null || echo "no git repo"
    echo "=== GPU ==="
    nvidia-smi
    echo "=== Python ==="
    which python
    python --version
    echo "=== Packages ==="
    python - <<'PY'
for pkg in ("torch", "transformers", "numpy", "modelscope"):
    try:
        m = __import__(pkg)
        print(f"{pkg}=={getattr(m, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{pkg}: IMPORT ERROR ({e})")
PY
    echo "=== Model dirs ==="
    ls -lh "$MODEL_ROOT" 2>/dev/null || true
    echo "=== Target config ==="
    ls -lh "$TARGET" 2>/dev/null || true
    echo "=== Draft config ==="
    ls -lh "$DRAFT" 2>/dev/null || true
    echo "=== Command ==="
    echo "MODEL_ROOT=$MODEL_ROOT TARGET=$TARGET DRAFT=$DRAFT GAMMA='$GAMMA' REPEAT=$REPEAT bash P5/run_p5.sh"
  } > "$LOG_DIR/env_snapshot.txt" 2>&1
else
  say "[dry] collect timestamp, git HEAD, nvidia-smi, python & package versions, model dirs -> $LOG_DIR/env_snapshot.txt"
fi

# ---------- B1: Download draft model ----------
say "== B1: Ensure draft model at $DRAFT =="
if [ -f "$DRAFT/config.json" ]; then
  say "Draft model already exists: $DRAFT"
else
  run modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir "$DRAFT"
fi

# ---------- B3: Self-test ----------
say "== B3: Self-test =="
if [ "$DRY" = 0 ]; then
  python spec_decode.py --self-test 2>&1 | tee "$LOG_DIR/self_test.log"
else
  say "[dry] python spec_decode.py --self-test | tee $LOG_DIR/self_test.log"
fi

# ---------- B4: Correctness verification ----------
say "== B4: Verify correctness (gamma=$GAMMA) =="
if [ "$DRY" = 0 ]; then
  # shellcheck disable=SC2086
  python spec_decode.py --verify-correctness \
    --target-model "$TARGET" --draft-model "$DRAFT" \
    --gamma $GAMMA 2>&1 | tee "$LOG_DIR/verify_correctness.log"
else
  say "[dry] python spec_decode.py --verify-correctness --target-model $TARGET --draft-model $DRAFT --gamma $GAMMA | tee $LOG_DIR/verify_correctness.log"
fi

# ---------- B5 & B6: Benchmark ----------
say "== B5/B6: Benchmark (gamma=$GAMMA, repeat=$REPEAT) =="
if [ "$DRY" = 0 ]; then
  # shellcheck disable=SC2086
  python spec_decode.py \
    --target-model "$TARGET" --draft-model "$DRAFT" \
    --gamma $GAMMA --repeat "$REPEAT" --also-time-target \
    --out P5/results_spec.csv --pos-out P5/acceptance_by_pos.csv \
    2>&1 | tee "$LOG_DIR/bench_spec.log"
else
  say "[dry] python spec_decode.py --target-model $TARGET --draft-model $DRAFT --gamma $GAMMA --repeat $REPEAT --also-time-target --out P5/results_spec.csv --pos-out P5/acceptance_by_pos.csv | tee $LOG_DIR/bench_spec.log"
fi

say "== Done =="
say "Outputs:"
say "  P5/results_spec.csv"
say "  P5/acceptance_by_pos.csv"
say "  $LOG_DIR/{env_snapshot.txt,self_test.log,verify_correctness.log,bench_spec.log}"
say "Next: scp P5/results_spec.csv P5/acceptance_by_pos.csv P5/logs/ back to local, commit, and shut down BayesDL instance."
