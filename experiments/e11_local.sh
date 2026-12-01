#!/bin/bash
# E11 from the laptop.
#   e11_local.sh sync    code, data, split, bank, vectors + plans -> pod (/workspace/e11). Checkpoints and saved
#                        reference generations come from E09's /workspace/e09/{ckpt,ref}.
#   e11_local.sh start   start e11_pod_run.sh (survives a dropped connection)
#   e11_local.sh pull    copy finished outputs back (partial generation files excluded)
# Pod address: POD_HOST, POD_PORT. PLANS (default "se_val routed_val").
set -uo pipefail
HERE=$(dirname "$0")
cd "$HERE/../../.." || exit 1
HOST=${POD_HOST:?set POD_HOST, e.g. root@1.2.3.4}
PORT=${POD_PORT:?set POD_PORT}
SSH="ssh -p $PORT -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15"
UP="rsync -rc"   # no -t: a RunPod network volume refuses to set file times
R=/workspace/e11
X=experiments/modal/experiments
L=experiments/modal/outputs/e11_restoration

case "${1:-}" in
  sync)
    $SSH "$HOST" "mkdir -p $R/code/$X $R/code/data $R/code/experiments/modal/artifacts/splits $R/plans" || exit 1
    $UP -e "$SSH" --exclude __pycache__ moe_interp "$HOST:$R/code/" || exit 1
    $UP -e "$SSH" $X/e07_generate.py $X/e10_gpu.py $X/e11_gpu.py $X/e11_pod_run.sh "$HOST:$R/code/$X/" || exit 1
    $UP -e "$SSH" data/alpacafarm_secalign_208x6.jsonl "$HOST:$R/code/data/" || exit 1
    $UP -e "$SSH" experiments/modal/artifacts/splits/af208_e09_records.json "$HOST:$R/code/experiments/modal/artifacts/splits/" || exit 1
    $UP -e "$SSH" experiments/modal/outputs/e10_mechanisms/plans/bank.npz $L/plans/ "$HOST:$R/plans/" || exit 1
    echo synced ;;
  start)
    env="OUT=$R/out"
    [ -n "${PLANS:-}" ] && env="$env PLANS='$PLANS'"
    $SSH "$HOST" "mkdir -p $R/out && { env $env nohup setsid bash $R/code/$X/e11_pod_run.sh >> $R/out/run.log 2>&1 < /dev/null & } && echo started" ;;
  pull)
    mkdir -p $L/raw
    rsync -rt -e "$SSH" --exclude .lock --exclude 'generations.partial.jsonl' "$HOST:$R/out/" "$L/raw/" && echo pulled ;;
  *) echo "usage: $0 sync|start|pull"; exit 2 ;;
esac
