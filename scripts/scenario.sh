#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH -N 3
#SBATCH --time=1:00:00
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --exclusive
#SBATCH --no-requeue
#
# One constructed workload: one node writes, two nodes read with TASKS ranks.
# WAIT_GRID=1 measures the 25 grid cells, WAIT_DARSHAN=1 writes a Darshan log per rank.
# WAIT_DARSHAN=consumer profiles only the rank on step node 1, local rank 0, which is the
# consumer of the deadline workload: profiling the producers would lengthen its window.
#   WAIT_GRID=1 WAIT_REPEATS=2 sbatch -J grid_s1_16_1 --ntasks-per-node=8 scripts/scenario.sh wait.experiments.s1_barrier 16
#   WAIT_DARSHAN=1 sbatch -J profile_s1_16 --ntasks-per-node=8 scripts/scenario.sh wait.experiments.s1_barrier 16
#   WAIT_DARSHAN=consumer sbatch -J profile_s3_32 --ntasks-per-node=16 scripts/scenario.sh wait.experiments.s3_deadline 32
#   WAIT_REPEATS=3 sbatch -J plain_s3_32 --ntasks-per-node=16 scripts/scenario.sh wait.experiments.s3_deadline 32
#   WAIT_REPEATS=7 sbatch -J s1_budget_16 --ntasks-per-node=8 scripts/scenario.sh wait.experiments.s1_barrier 16
set -eu
MODULE=$1
TASKS=$2
BASE=/arf/scratch/$USER/wait/$SLURM_JOB_ID
LEDGER=$PWD/out/ledgers/${SLURM_JOB_NAME}.jsonl
mkdir -p "$BASE"
export WAIT_SCALE=$TASKS
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
export WAIT_COORDINATOR=${NODES[1]}
echo "writer=${NODES[0]} readers=${NODES[1]},${NODES[2]} x $TASKS module=$MODULE git=$(git rev-parse --short HEAD) repeats=${WAIT_REPEATS:-module} grid=${WAIT_GRID:-no}"
srun -N1 -n1 -w "${NODES[0]}" \
    python3 -m wait.run "$MODULE" prepare --base "$BASE" --ledger "$LEDGER"
EXP=ALL
if [ -n "${WAIT_DARSHAN:-}" ]; then
    LOGDIR=/arf/scratch/$USER/darshan_logs/$SLURM_JOB_ID; mkdir -p "$LOGDIR"
    EXP=ALL,LD_PRELOAD=$HOME/opt/darshan-3.5.0-nompi/lib/libdarshan.so,DARSHAN_ENABLE_NONMPI=1,DARSHAN_LOGDIR=$LOGDIR,DXT_ENABLE_IO_TRACE=1,DARSHAN_CONFIG_PATH=$PWD/scripts/darshan.conf
fi
RUN=(python3 -m wait.run "$MODULE" measure --base "$BASE" --ledger "$LEDGER")
if [ "${WAIT_DARSHAN:-}" = consumer ]; then
    EXP=${EXP/LD_PRELOAD=/DARSHAN_LIB=}
    RUN=(bash -c '[ "$SLURM_NODEID.$SLURM_LOCALID" = 1.0 ] && export LD_PRELOAD=$DARSHAN_LIB; exec "$@"' _ "${RUN[@]}")
fi
if [ "$TASKS" -lt 2 ]; then
    srun -N1 -n1 -w "${NODES[1]}" --export="$EXP" "${RUN[@]}"
else
    srun -N2 -n"$TASKS" -w "${NODES[1]},${NODES[2]}" --export="$EXP" "${RUN[@]}"
fi
python3 -m wait.run --reap --base "$BASE" --ledger "$LEDGER"
find "$BASE" -depth -type d -empty -delete 2>/dev/null || true
