#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/p3env/bin/activate
cd ~/nlp1-project

for step in "$@"; do
    echo "== $step $(date +%H:%M:%S)"
    python -u -m $step || exit 1
done
echo "== done $(date +%H:%M:%S)"
