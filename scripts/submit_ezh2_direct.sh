#!/bin/bash
#SBATCH --job-name=ezh2_direct
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/ezh2_direct_%j.out
#SBATCH --error=logs/ezh2_direct_%j.err

mkdir -p logs

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH

VAL_DIR="/home/dongwookim/COGS181/data/cardiomyocyte_validation"
MODEL="/home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model"
OUT="/home/dongwookim/COGS181/data/processed/benchmark_results"

cd /home/dongwookim/COGS181/analyzing_code/

echo "============================================"
echo "EZH2 ChIP-seq Direct Validation"
echo "Start: $(date)"
echo "============================================"

echo "Available EZH2 files:"
ls ${VAL_DIR}/*EZH2* 2>/dev/null || echo "No EZH2 files found"

# ==========================================
# 1순위: WT Stg5 EZH2 vs Random
# ==========================================
echo ""
echo "===== Analysis 1: WT Stg5 EZH2 vs Random ====="
${PYTHON} benchmark_ezh2_direct.py \
    --wt_file ${VAL_DIR}/WT_stg5_EZH2.1e-2_peaks.sorted.narrowPeak \
    --model_path ${MODEL} \
    --seq_len 1024 \
    --output_dir ${OUT} \
    --label stg5

# ==========================================
# 2순위: WT Stg4 vs KO Stg4 (같은 stage 비교)
# ==========================================
echo ""
echo "===== Analysis 2: WT Stg4 vs KO Stg4 EZH2 ====="
${PYTHON} benchmark_ezh2_direct.py \
    --wt_file ${VAL_DIR}/WT_stg4_EZH2.1e-2_peaks.sorted.narrowPeak \
    --ko_files ${VAL_DIR}/KO6_stg4_EZH2.1e-2_peaks.sorted.narrowPeak \
               ${VAL_DIR}/KO24_stg4_EZH2.1e-2_peaks.sorted.narrowPeak \
    --model_path ${MODEL} \
    --seq_len 1024 \
    --output_dir ${OUT} \
    --label stg4_vs_ko

echo "============================================"
echo "End: $(date)"
echo "============================================"