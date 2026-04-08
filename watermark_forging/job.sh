#!/bin/bash
#SBATCH --account=training2610
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_%j.out

cd /p/scratch/training2610/mullaji1/watermark_forging
source /p/scratch/training2610/mullaji1/llm_dataset_inference/.venv/bin/activate

METHOD=${1:-highpass}
ALPHA=${2:-0.25}
SIGMA=${3:-1.5}

echo "=== Watermark Forgery Job ==="
echo "Method: $METHOD  Alpha: $ALPHA  Sigma: $SIGMA"
echo ""

srun python run_pipeline.py \
    --method "$METHOD" \
    --alpha "$ALPHA" \
    --sigma "$SIGMA" \
    --submit

echo "Done!"
