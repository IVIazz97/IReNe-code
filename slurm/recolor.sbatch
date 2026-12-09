#!/bin/bash
# Select neurons, recolour and evaluate. One scene per array task.
#   export DATA=<data folder> OUT=<output folder> ENV=<file that activates the environment>
#   sbatch --account=<account> --partition=<partition> --array=0-19 --dependency=aftercorr:<base job> slurm/recolor.sbatch
# Optional: VARIANTS="irene soft_seg last_layer full_mlp" (default: irene)  SEEDS="0 1 2"  BASE=<folder of the base models>
#SBATCH --job-name=irene_recolor
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --mem=100G
#SBATCH --time=02:00:00
source "$ENV"
set -e
SCENE=${SCENE:-$(python -c "from irene.config import list_scenes; print(list_scenes()[$SLURM_ARRAY_TASK_ID])")}
BASE=${BASE:-$OUT/base}/$SCENE
echo "$SCENE on $(hostname), commit $(git rev-parse --short HEAD)"
NEURONS=$OUT/neurons/$SCENE.json
python select_neurons.py "$SCENE" --data_root "$DATA" --base "$BASE" --out "$NEURONS" $SELECT_ARGS
for SEED in ${SEEDS:-0}; do
    for VARIANT in ${VARIANTS:-irene}; do
        RESULT=$OUT/$VARIANT/seed$SEED/$SCENE
        python recolor.py "$SCENE" --data_root "$DATA" --base "$BASE" --neurons "$NEURONS" --variant "$VARIANT" \
            --seed "$SEED" --out "$RESULT" $RECOLOR_ARGS
        python evaluate.py "$SCENE" --data_root "$DATA" --base "$BASE" --recolor "$RESULT" $EVAL_ARGS
    done
done
