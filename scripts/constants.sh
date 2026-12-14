#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --time=0:10:00
#SBATCH --no-requeue
#SBATCH --output=out/logs/%x-%j.out
#
# usage: sbatch -J constants --dependency=afterok:<a2>:<a6> scripts/constants.sh
#
# The scenarios allocate with constants.json, so it is refitted from the new A2
# and A6 ledgers and committed before any scenario starts: an uncommitted change
# would put "+dirty" in every scenario row's git_rev.
set -eu
python3 -B analysis/report.py
git diff --stat -- constants.json
if ! git diff --quiet -- constants.json; then
    git add constants.json out/ledgers/a2.jsonl out/ledgers/a6.jsonl
    git commit -q -m "constants.json refitted from A2 and A6 (job $SLURM_JOB_ID)"
fi
git log --oneline -1
