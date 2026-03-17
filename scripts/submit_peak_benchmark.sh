#!/bin/bash
#SBATCH --job-name=peak_bench
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/peak_bench_%j.out
#SBATCH --error=logs/peak_bench_%j.err

mkdir -p logs

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH

VAL_DIR="/home/dongwookim/COGS181/data/cardiomyocyte_validation"
cd /home/dongwookim/COGS181/analyzing_code/

echo "============================================"
echo "Peak-Level Benchmark"
echo "Start: $(date)"
echo "============================================"

${PYTHON} benchmark_peak_level.py \
    --wt_h3k27me3 ${VAL_DIR}/WT_H3K27me3_merged.bed \
    --ko_h3k27me3 ${VAL_DIR}/KO_H3K27me3_merged.bed \
    --model_path /home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model \
    --seq_len 1024 \
    --output_dir /home/dongwookim/COGS181/data/processed/benchmark_results

echo "============================================"
echo "End: $(date)"
echo "============================================"