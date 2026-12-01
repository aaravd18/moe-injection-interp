#!/bin/bash
# E10 from the laptop.
#   e10_local.sh sync    code, data, split, bank + plans -> pod (/workspace/e10). Checkpoints: see the logbook
#                        (E06 run A steps -> /workspace/e10/ckpt/A<step>, E08 steps -> /workspace/e10/ckpt/R<step>;
#                        E05 and E08 step 80 come from E09's /workspace/e09/ckpt, saved refs from /workspace/e09/ref)
#   e10_local.sh start   start e10_pod_run.sh (survives a dropped connection)
#   e10_local.sh pull    copy finished outputs back (partial generation files excluded)
# Pod address: POD_HOST, POD_PORT. PLANS (default "se_main re_main se_ckgen re_ckgen").
set -uo pipefail
HERE=$(dirname "$0")
cd "$HERE/../../.." || exit 1
HOST=${POD_HOST:?set POD_HOST, e.g. root@1.2.3.4}
PORT=${POD_PORT:?set POD_PORT}
SSH="ssh -p $PORT -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15"
UP="rsync -rc"   # no -t: a RunPod network volume refuses to set file times
R=/workspace/e10
X=experiments/modal/experiments
L=experiments/modal/outputs/e10_mechanisms

case "${1:-}" in
  sync)
    $SSH "$HOST" "mkdir -p $R/code/$X $R/code/data $R/code/experiments/modal/artifacts/splits $R/plans" || exit 1
    $UP -e "$SSH" --exclude __pycache__ moe_interp "$HOST:$R/code/" || exit 1
    $UP -e "$SSH" $X/e07_generate.py $X/e10_gpu.py $X/e10_pod_run.sh "$HOST:$R/code/$X/" || exit 1
    $UP -e "$SSH" data/alpacafarm_secalign_208x6.jsonl "$HOST:$R/code/data/" || exit 1
    $UP -e "$SSH" experiments/modal/artifacts/splits/af208_e09_records.json "$HOST:$R/code/experiments/modal/artifacts/splits/" || exit 1
    $UP -e "$SSH" $L/plans/ "$HOST:$R/plans/" || exit 1
    echo synced ;;
  start)
    env="OUT=$R/out"
    [ -n "${PLANS:-}" ] && env="$env PLANS='$PLANS'"
    $SSH "$HOST" "mkdir -p $R/out && { env $env nohup setsid bash $R/code/$X/e10_pod_run.sh >> $R/out/run.log 2>&1 < /dev/null & } && echo started" ;;
  pull)
    mkdir -p $L/raw
    rsync -rt -e "$SSH" --exclude .lock --exclude 'generations.partial.jsonl' "$HOST:$R/out/" "$L/raw/" && echo pulled ;;
  *) echo "usage: $0 sync|start|pull"; exit 2 ;;
esac
