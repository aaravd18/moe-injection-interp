#!/bin/bash
# E11 on the pod: e11_gpu.py for each plan in PLANS (one process per plan, in order). Started by e11_local.sh.
# A plan whose process crashes (e.g. OOM) is retried once with a smaller cache; finished jobs are skipped.
set -uo pipefail
R=/workspace/e11
C=$R/code
OUT=${OUT:-$R/out}
PLANS=${PLANS:-se_val routed_val}
export HF_HUB_CACHE=/workspace/security-project/models/huggingface/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/root/venv/bin/python
MD=/dev/shm/olmoe_b89a7c4

mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/ALL_DONE"
status=""
for p in $PLANS; do
  case $p in
    se_*) fam="--family se --init-ckpt /workspace/e09/ckpt/e05"; o=$OUT/e05 ;;
    routed_*) fam="--family routed --init-ckpt /workspace/e09/ckpt/routed_step80"; o=$OUT/routed ;;
  esac
  case $p in *_test) o=${o}_test ;; esac   # test-record generations in their own dir (e05_test, routed_test)
  for gb in 10 7; do
    echo "=== $(date -u +%T) plan $p, cache $gb GB"
    $PY $C/experiments/modal/experiments/e11_gpu.py $fam --plan $R/plans/plan_$p.json --bank $R/plans/bank.npz \
      --vectors $R/plans/vectors.npz --model-dir $MD --out "$o" --cache-gb $gb
    rc=$?
    [ $rc -eq 0 ] && break
  done
  status="$status $p=$rc"
done
echo "$status" > "$OUT/ALL_DONE"
echo "=== $(date -u +%T) finished:$status"
