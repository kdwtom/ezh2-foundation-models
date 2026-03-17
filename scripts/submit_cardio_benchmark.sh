#!/bin/bash
#SBATCH --job-name=cardio_bench
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/cardio_bench_%j.out
#SBATCH --error=logs/cardio_bench_%j.err

# ==========================================
# Cardiomyocyte EZH1 KO 벤치마크
#
# 사전 준비:
#   /home/dongwookim/COGS181/data/cardiomyocyte_validation/ 에 아래 파일 업로드:
#     - KO6_stg5_K27me3.peaks.sorted.broadPeak
#     - KO24_stg5_K27me3.peaks.sorted.broadPeak
#     - WT_stg5_K27me3.1e-2_peaks.sorted.broadPeak
#     - Stg5_H3K27me3.1e-2_peaks.sorted.broadPeak
#
# 사용법:
#   sbatch submit_cardio_benchmark.sh
# ==========================================

mkdir -p logs

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH
# bedtools는 alphagenome 환경에 있으므로 PATH에 추가
export PATH=/home/dongwookim/miniconda3/envs/sbc_py3/bin:$PATH

VAL_DIR="/home/dongwookim/COGS181/data/cardiomyocyte_validation"
cd ${VAL_DIR}

echo "============================================"
echo "Step 1: Merge WT and KO broadPeak files"
echo "============================================"

# WT merge: 2개 WT 파일을 합치고 → sort → bedtools merge
cat WT_stg5_K27me3.1e-2_peaks.sorted.broadPeak \
    Stg5_H3K27me3.1e-2_peaks.sorted.broadPeak \
    | sort -k1,1 -k2,2n \
    | bedtools merge -i - \
    > WT_H3K27me3_merged.bed

echo "   WT merged: $(wc -l < WT_H3K27me3_merged.bed) peaks"

# KO merge: 2개 KO 파일을 합치고 → sort → bedtools merge
cat KO6_stg5_K27me3.1e-2_peaks.sorted.broadPeak \
    KO24_stg5_K27me3.1e-2_peaks.sorted.broadPeak \
    | sort -k1,1 -k2,2n \
    | bedtools merge -i - \
    > KO_H3K27me3_merged.bed

echo "   KO merged: $(wc -l < KO_H3K27me3_merged.bed) peaks"

echo "============================================"
echo "Step 2: Run benchmark"
echo "============================================"

cd /home/dongwookim/COGS181/analyzing_code/

# DNABERT-2 1024bp 모델 기준 벤치마크
${PYTHON} benchmark_cardio.py \
    --wt_h3k27me3 ${VAL_DIR}/WT_H3K27me3_merged.bed \
    --ko_h3k27me3 ${VAL_DIR}/KO_H3K27me3_merged.bed \
    --model_path /home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model \
    --seq_len 1024 \
    --output_dir /home/dongwookim/COGS181/data/processed/benchmark_results

echo "============================================"
echo "End: $(date)"
echo "============================================"