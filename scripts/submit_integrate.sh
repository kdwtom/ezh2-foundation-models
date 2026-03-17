#!/bin/bash
#SBATCH --job-name=ag_dnabert2
#SBATCH --partition=compute
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-25%4
#SBATCH --output=logs/integrate_%A_%a.out
#SBATCH --error=logs/integrate_%A_%a.err

# ==========================================
# AlphaGenome x DNABERT-2 통합 분석 (26개 cell 전체)
#
# 사용법:
#   sbatch submit_integrate_all.sh             # 26개 전부
#   sbatch --array=5 submit_integrate_all.sh   # K562만
# ==========================================

CELLS=(
    "H1"
    "A673"
    "PC-3"
    "PC-9"
    "GM12878"
    "K562"
    "HepG2"
    "GM23248"
    "HCT116"
    "astrocyte"
    "B_cell"
    "DND-41"
    "endothelial_cell_of_umbilical_vein"
    "fibroblast_of_dermis"
    "fibroblast_of_lung"
    "HeLa-S3"
    "hepatocyte"
    "keratinocyte"
    "mammary_epithelial_cell"
    "myotube"
    "neural_cell"
    "neural_progenitor_cell"
    "OCI-LY1"
    "SK-N-MC"
    "skeletal_muscle_myoblast"
    "GM23338"
)

CELL_NAME=${CELLS[$SLURM_ARRAY_TASK_ID]}

if [ -z "${CELL_NAME}" ]; then
    echo "❌ Invalid SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
    exit 1
fi

mkdir -p logs

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3

cd /home/dongwookim/COGS181/analyzing_code/

echo "============================================"
echo "Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Cell: ${CELL_NAME}"
echo "Start: $(date)"
echo "Node: $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

${PYTHON} integrate_ag_dnabert2.py \
    --cell ${CELL_NAME} \
    --ranking_dir /home/dongwookim/alphagenome_research/test_code/results_scorer \
    --output_dir /home/dongwookim/final_SBC/result/integration_v2

echo "============================================"
echo "End: $(date)"
echo "============================================"