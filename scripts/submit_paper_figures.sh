#!/bin/bash
#SBATCH --job-name=paper_figs
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/paper_figs_%j.out
#SBATCH --error=logs/paper_figs_%j.err

mkdir -p logs

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH

cd /home/dongwookim/COGS181/analyzing_code/

echo "============================================"
echo "Paper Figure Generation"
echo "Start: $(date)"
echo "============================================"

# ==========================================
# 사용법:
#   전체: sbatch submit_paper_figures.sh
#   bar chart만: --mode bar (GPU 불필요)
#   confusion matrix만: --mode cm
#   attention만: --mode attn
#
# 모델 경로를 맞게 수정하세요:
# ==========================================

${PYTHON} generate_paper_figures.py \
    --mode all \
    --test_csv /home/dongwookim/COGS181/data/processed/seq_1024_gcdecile/test.csv \
    --model_path /home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model

echo "============================================"
echo "End: $(date)"
echo "============================================"