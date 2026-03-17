#!/bin/bash
#SBATCH --job-name=plot_dnabert
#SBATCH --output=logs/plot_%j.out
#SBATCH --error=logs/plot_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1          # 🔥 GPU 1대만 살짝 빌립니다.
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00       # 30분이면 차고 넘칩니다.

mkdir -p logs

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dnabert2

# 토크나이저 에러 방지 (선택)
export TOKENIZERS_PARALLELISM=false

echo "🚀 Drawing Plots on GPU..."
python plot_metrics_dnabert2.py
echo "🎉 Plotting Finished!"