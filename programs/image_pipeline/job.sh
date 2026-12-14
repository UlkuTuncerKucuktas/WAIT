#!/bin/bash
#SBATCH -p barbun
#SBATCH -A ukucuktas
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=10
#SBATCH --output=/arf/scratch/ukucuktas/logs/%x-%j.out
#SBATCH --exclusive
#SBATCH --no-requeue
#
# The image pipeline with its files under /arf/home.  Node 0 stages the copies,
# nodes 1 and 2 train with 4 ranks each (train_multi.py, 5 epochs).
#   sbatch -N1 -J image_data programs/image_pipeline/job.sh data
#   WAIT_IMG_MODELS=tiny sbatch -N 3 --time=6:00:00 -J image_profile programs/image_pipeline/job.sh profile 3
#   WAIT_IMG_MODELS=tiny sbatch -N 3 --time=8:00:00 -J image_tiny_0 programs/image_pipeline/job.sh run 3 0
#   WAIT_IMG_MODELS=tiny WAIT_IMG_ARMS="default_home wait_menu reading_sonnet" sbatch -p debug -C barbun -N 3 --time=2:30:00 -J image_reading_0 programs/image_pipeline/job.sh run 3 0
# data:    builds the master tgz: training images of imagenette2-160 and
#          validation images of imagenette2-320.
# profile: REPEATS Darshan profiles of default_home per model, read 30 min
#          after staging, into out/profiles/image/<model>/profile_<i>_{counts,tpb}.json.
# run:     per repeat, every (model, arm) copy is staged in shuffled order, the
#          job sleeps until the first copy is 30 min old, then reads the copies
#          in the staging order.
set -eu
MODE=$1; REPEATS=${2:-0}; REP0=${3:-0}
DELAY=1800
SIF=$HOME/containers/pytorch.sif
HERE=$PWD/programs/image_pipeline
W=/arf/scratch/$USER/imagenette
MASTER=$W/imagenette_mix.tgz
ROOTNAME=imagenette_mix
DATA=$HOME/wait_data
mkdir -p "$W"
if [ "$MODE" = data ]; then
    cd $W
    test -s imagenette2-160.tgz || curl -sSfLO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
    test -s imagenette2-320.tgz || curl -sSfLO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
    python3 -B $HERE/make_mix.py imagenette2-160.tgz imagenette2-320.tgz imagenette_mix.tgz
    exit 0
fi

LEDGER=$PWD/out/ledgers/${SLURM_JOB_NAME}.jsonl
mkdir -p "$DATA"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
WRITER=${NODES[0]}; READERS=("${NODES[@]:1}"); K=${#READERS[@]}
RLIST=$(IFS=,; echo "${READERS[*]}")
export WAIT_COORDINATOR=${READERS[0]}
export WAIT_SCALE=$((4 * K))
export WAIT_IMG_WORKERS=6 WAIT_IMG_PREFETCH=8 WAIT_IMG_EVAL_SCALE=1.25
GIT=$(git rev-parse --short HEAD)
echo "mode=$MODE writer=$WRITER readers=$RLIST git=$GIT repeats=$REPEATS rep0=$REP0"

stage() { srun -N1 -n1 -w "$WRITER" python3 -B $HERE/stage.py "$MASTER" "$1" "$2" "$3" | tail -1; }
sleep_until_old() {
    wake=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['staged_end'] + $DELAY)" "$1")
    left=$(python3 -c "import time; print(max(0, int($wake - time.time() + 1)))")
    echo "sleep $left s"; sleep "$left"
}

if [ "$MODE" = profile ]; then
    DENV=LD_PRELOAD=$HOME/opt/darshan-3.5.0-nompi/lib/libdarshan.so,DARSHAN_ENABLE_NONMPI=1,DARSHAN_CONFIG_PATH=$PWD/scripts/darshan.conf,WAIT_DARSHAN_WORKER_EXIT=1
    declare -A ST=()
    LIST=""
    for model in ${WAIT_IMG_MODELS:-tiny mobilenet}; do for i in $(seq 1 "$REPEATS"); do LIST="$LIST $model:$i"; done; done
    for p in $LIST; do
        ST[$p]=$(stage out/inputs/image/plan_profile.json default_home "$DATA/prof_${SLURM_JOB_ID}_${p/:/_}")
    done
    first=${LIST# }; first=${first%% *}
    sleep_until_old "${ST[$first]}"
    for p in $LIST; do
        model=${p%%:*}; i=${p#*:}; copy=$DATA/prof_${SLURM_JOB_ID}_${model}_$i
        logs=$W/darshan_${SLURM_JOB_ID}_${model}_$i; out=$PWD/out/profiles/image/$model; mkdir -p $logs $out
        cell=$(python3 -c "import json,sys,time; s=json.loads(sys.argv[1]); s.update({'arm':'darshan_profile','condition':'delayed','profile':$i,'slurm_job':'$SLURM_JOB_ID','git_rev':'$GIT','age_s':round(time.time()-s['staged_end'],1)}); print(json.dumps(s))" "${ST[$p]}")
        WAIT_IMG_MODEL=$model srun -N"$K" --ntasks-per-node=4 -w "$RLIST" apptainer exec -B /arf --env "$DENV,DARSHAN_LOGDIR=$logs" $SIF \
            python3 -I $HERE/train_multi.py $copy/$ROOTNAME $PWD/out/ledgers/image_profile.jsonl "$cell"
        python3 -B $HERE/darshan_counts.py $copy $logs $out/profile_${i}_counts.json
        python3 -B $HERE/darshan_tpb.py $logs $ROOTNAME/ $out/profile_${i}_tpb.json
        rm -rf "$copy"
    done
    exit 0
fi

for rep in $(seq "$REP0" $((REP0 + REPEATS - 1))); do
    PAIRS=$(python3 -c "import random; m='${WAIT_IMG_MODELS:-tiny mobilenet}'.split(); a='${WAIT_IMG_ARMS:-default_home size counts tpb wait_menu}'.split(); p=[x+':'+y for x in m for y in a]; random.Random('$SLURM_JOB_ID/$rep').shuffle(p); print(' '.join(p))")
    declare -A ST=()
    for p in $PAIRS; do
        model=${p%%:*}; arm=${p#*:}
        ST[$p]=$(stage out/inputs/image/$model/plan.json "$arm" "$DATA/img_${SLURM_JOB_ID}_${model}_${arm}_r${rep}")
        echo "staged $p $(date +%T) ${ST[$p]}"
    done
    first=${PAIRS%% *}
    sleep_until_old "${ST[$first]}"
    for p in $PAIRS; do
        model=${p%%:*}; arm=${p#*:}; copy=$DATA/img_${SLURM_JOB_ID}_${model}_${arm}_r${rep}
        cell=$(python3 -c "import json,sys,time; s=json.loads(sys.argv[1]); s.update({'arm':'$arm','repeat':$rep,'condition':'delayed','reader_nodes':$K,'slurm_job':'$SLURM_JOB_ID','git_rev':'$GIT','writer':'$WRITER','data_root':'$DATA','age_s':round(time.time()-s['staged_end'],1)}); print(json.dumps(s))" "${ST[$p]}")
        WAIT_IMG_MODEL=$model srun -N"$K" --ntasks-per-node=4 -w "$RLIST" apptainer exec -B /arf $SIF \
            python3 -I $HERE/train_multi.py $copy/$ROOTNAME $LEDGER "$cell"
        rm -rf "$copy"
    done
    unset ST
done
