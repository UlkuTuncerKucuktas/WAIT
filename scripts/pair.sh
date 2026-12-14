#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --exclusive
#SBATCH --no-requeue
#
# Write on one node, wait WAIT_POOL_DELAY_S seconds, read on the other.
#   sbatch -J dom_saving scripts/pair.sh wait.experiments.a2_tier_benefit
#   WAIT_POOL_DELAY_S=1800 sbatch -J read_cost_delayed scripts/pair.sh wait.experiments.a8_pools
set -eu
MODULE=$1
BASE=/arf/scratch/$USER/wait/$SLURM_JOB_ID
LEDGER=$PWD/out/ledgers/${SLURM_JOB_NAME}.jsonl
mkdir -p "$BASE"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "writer=${NODES[0]} reader=${NODES[1]} module=$MODULE git=$(git rev-parse --short HEAD) delay=${WAIT_POOL_DELAY_S:-0}"
srun -N1 -n1 -w "${NODES[0]}" python3 -m wait.run "$MODULE" prepare --base "$BASE" --ledger "$LEDGER"
sleep "${WAIT_POOL_DELAY_S:-0}"
srun -N1 -n1 -w "${NODES[1]}" python3 -m wait.run "$MODULE" measure --base "$BASE" --ledger "$LEDGER"
python3 -m wait.run --reap --base "$BASE" --ledger "$LEDGER"
find "$BASE" -depth -type d -empty -delete 2>/dev/null || true
