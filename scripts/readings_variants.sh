#!/bin/bash
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A ukucuktas
#SBATCH -J readings_var
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --time=4:00:00
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --no-requeue
#
# Three readings per model of every variant in agent/variants/expected.json, into
# labels/variants. Existing files are skipped. Needs CLAUDE_CODE_OAUTH_TOKEN in
# the submitting environment.
#   sbatch scripts/readings_variants.sh
set -eu
DIR=labels/variants
echo "host=$(hostname) dir=$DIR git=$(git rev-parse --short HEAD) $(~/.local/bin/claude --version)"
mkdir -p "$DIR"
python3 -B - "$DIR" <<'PY' | xargs -P 6 -L 1 bash -c 'f=$0; out=$1; names=$2; model=$3; [ -s "$out" ] || python3 -B -m agent.classify "$f" --names "$names" --model "$model" --out "$out" > /dev/null 2> "$out.err" || echo "FAIL $out"; [ -s "$out.err" ] || rm -f "$out.err"'
import json, sys
d = sys.argv[1]
exp = json.load(open("agent/variants/expected.json"))
for sc in sorted(exp):
    for v in sorted(exp[sc]):
        for model in ("claude-opus-5", "claude-sonnet-5"):
            for run in range(3):
                print("agent/variants/%s/%s.py %s/%s_%s_%s_%d.json %s %s" % (
                    sc, v, d, sc, v, model, run, ",".join(exp[sc][v]["names"]), model))
PY
echo "done $(ls $DIR/*.json | wc -l) readings"
