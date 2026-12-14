#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH --time=0:50:00
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --exclusive
#SBATCH --no-requeue
#
# The forcing workload, read 30 min after writing. Each repeat is a prepare job
# that submits its measure job and the next prepare job.
#   WAIT_SPLIT_REPEAT=1 WAIT_REPEATS=1 WAIT_BASE_ROOT=$HOME/jise_data/s6 WAIT_S6_STEPS=200 \
#   WAIT_S6_CHUNK_KIB=64 WAIT_S6_CHUNK_MIB_PER_RANK=50 WAIT_S6_HASHES=64 \
#   WAIT_S6_ARMS="default_home size counts_profile tpb wait_menu" \
#   sbatch -N1 -J forcing_probe_1_prep scripts/split.sh prepare wait.experiments.s6_forcing 16 forcing_probe 1 12
# Repeats 11 and 12 failed the disk check and were replaced by 13 and 14.
# The three profiles of Counts and Time per byte, with half the computation:
#   WAIT_DARSHAN=1 WAIT_S6_HASHES=32 WAIT_S6_ARMS=default_home, the other settings as above,
#   with -J forcing_profile_1_prep ... forcing_profile 1 3
set -eu
MODE=$1; MODULE=$2; TASKS=$3
if [ "$MODE" = prepare ]; then TAGBASE=$4; INDEX=$5; COUNT=$6; TAG=${TAGBASE}_$INDEX; else TAG=$4; fi
BASE=${WAIT_BASE_ROOT:-/arf/scratch/$USER/wait}/split_$TAG
LEDGER=$PWD/out/ledgers/$TAG.jsonl
export WAIT_SCALE=$TASKS WAIT_PREP_DELAY_S=${WAIT_PREP_DELAY_S:-1800}
if [ -n "${WAIT_SPLIT_REPEAT:-}" ]; then export WAIT_REPEAT0=${TAG##*_}; fi
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "mode=$MODE nodes=${NODES[*]} module=$MODULE tag=$TAG git=$(git rev-parse --short HEAD) delay=$WAIT_PREP_DELAY_S base=$BASE"
if [ "$MODE" = prepare ]; then
    mkdir -p "$BASE"
    srun -N1 -n1 -w "${NODES[0]}" python3 -m wait.run "$MODULE" prepare --base "$BASE" --ledger "$LEDGER"
    srun -N1 -n1 -w "${NODES[0]}" python3 -m wait.disk_probe write "$BASE/probe"
    SELF=$PWD/scripts/split.sh
    sub() { (for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done; sbatch --parsable "$@"); }
    m=$(sub -N2 --ntasks-per-node=8 -x "$(hostname -s)" -J "$TAG" "$SELF" measure "$MODULE" "$TASKS" "$TAG")
    echo "measure job $m"
    if [ "$INDEX" -lt "$COUNT" ]; then
        n=$(sub -N1 -d afterany:$m -J "${TAGBASE}_$((INDEX + 1))_prep" "$SELF" prepare "$MODULE" "$TASKS" "$TAGBASE" $((INDEX + 1)) "$COUNT")
        echo "next prepare job $n"
    fi
    exit 0
fi
export WAIT_COORDINATOR=${NODES[0]}
left=$(python3 - "$BASE" "$WAIT_PREP_DELAY_S" <<'PY'
import glob, json, os, sys, time
w = [json.load(open(p))["written_ns"] for p in glob.glob(os.path.join(sys.argv[1], "**", "provenance.json"), recursive=True)]
print(max(0, int(min(w) / 1e9 + float(sys.argv[2]) - time.time() + 1)) if w else 0)
PY
)
echo "sleep $left s"; sleep "$left"
srun -N1 -n1 -w "${NODES[1]}" python3 -m wait.disk_probe read "$BASE/probe" "$PWD/out/ledgers/${TAG}_probe.jsonl"
EXP=ALL
if [ -n "${WAIT_DARSHAN:-}" ]; then
    LOGDIR=/arf/scratch/$USER/darshan_logs/$SLURM_JOB_ID; mkdir -p "$LOGDIR"
    EXP=ALL,LD_PRELOAD=$HOME/opt/darshan-3.5.0-nompi/lib/libdarshan.so,DARSHAN_ENABLE_NONMPI=1,DARSHAN_LOGDIR=$LOGDIR,DXT_ENABLE_IO_TRACE=1,DARSHAN_CONFIG_PATH=$PWD/scripts/darshan.conf
fi
srun -N2 -n"$TASKS" -w "${NODES[0]},${NODES[1]}" --export="$EXP" \
    python3 -m wait.run "$MODULE" measure --base "$BASE" --ledger "$LEDGER"
python3 -m wait.run --reap --base "$BASE" --ledger "$LEDGER"
rm -rf "$BASE"
