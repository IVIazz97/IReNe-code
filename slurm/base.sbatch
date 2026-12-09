#!/bin/bash
# Train and evaluate the base model of one scene per array task.
#   export DATA=<data folder> OUT=<output folder> ENV=<file that activates the environment>
#   sbatch --account=<account> --partition=<partition> --array=0-19 slurm/base.sbatch
# After a timeout, resubmit with TRAIN_ARGS=--resume
#SBATCH --job-name=irene_base
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --mem=100G
#SBATCH --time=04:00:00
source "$ENV"
set -e
SCENE=${SCENE:-$(python -c "from irene.config import list_scenes; print(list_scenes()[$SLURM_ARRAY_TASK_ID])")}
echo "$SCENE on $(hostname), commit $(git rev-parse --short HEAD)"
python main_nerf.py "$SCENE" --data_root "$DATA" --out "$OUT/base/$SCENE" --seed "${SEED:-0}" $TRAIN_ARGS
python evaluate.py "$SCENE" --data_root "$DATA" --base "$OUT/base/$SCENE"
