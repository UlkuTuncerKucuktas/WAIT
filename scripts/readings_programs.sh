#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH -J readings_programs
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --time=2:00:00
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --no-requeue
#
# Five readings per model of the forcing workload and the image pipeline, into
# labels/programs. Needs CLAUDE_CODE_OAUTH_TOKEN in the submitting environment.
#   sbatch scripts/readings_programs.sh
set -eu
OUT=$PWD/labels/programs
mkdir -p "$OUT"
echo "host=$(hostname) git=$(git rev-parse --short HEAD) $(~/.local/bin/claude --version)"
one() {
    python3 -B -m agent.classify "$2" --names "$3" --model "$4" \
        --out "$OUT/$1_$4_named_$5.json" > /dev/null || echo "failed $1 $4 $5"
}
for model in claude-opus-5 claude-sonnet-5; do
    for i in 0 1 2 3 4; do
        one s6 wait/experiments/s6_forcing.py forcing,chunk $model $i &
        one image_mix programs/image_pipeline/train_multi.py train_images,val_images $model $i &
        wait
    done
done
