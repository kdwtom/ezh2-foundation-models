#!/bin/bash
#SBATCH --job-name=HOMER_Motif
#SBATCH --output=logs/homer_%A_%a.out
#SBATCH --error=logs/homer_%A_%a.err
#SBATCH --time=04:00:00             
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-25

# ==========================================
# 1. 확실한 Conda 환경 활성화 (Slurm 환경 변수 끊김 해결)
# ==========================================
source /home/dongwookim/miniconda3/etc/profile.d/conda.sh
conda activate alphagenome

# ==========================================
# 2. HOMER 실행 파일 절대 경로 찾기 (명령어 못 찾는 문제 해결)
# ==========================================
HOMER_EXEC=$(find $CONDA_PREFIX -name "findMotifsGenome.pl" | head -n 1)

if [ -z "$HOMER_EXEC" ]; then
    echo "Error: findMotifsGenome.pl not found. Check HOMER installation."
    exit 1
fi

echo "Found HOMER at: $HOMER_EXEC"

# ==========================================
# 3. 데이터 설정 및 폴더 생성 (metadata.csv 기반 26 cell lines)
# ==========================================
CELLS=(
    "PC-3" "PC-9" "keratinocyte" "GM23248"
    "fibroblast_of_lung" "B_cell" "endothelial_cell_of_umbilical_vein"
    "H1" "HCT116" "neural_cell" "fibroblast_of_dermis"
    "hepatocyte" "mammary_epithelial_cell" "OCI-LY1"
    "DND-41" "GM12878" "A673" "GM23338"
    "skeletal_muscle_myoblast" "SK-N-MC" "HepG2"
    "neural_progenitor_cell" "HeLa-S3" "K562"
    "astrocyte" "myotube"
)
CURRENT_CELL=${CELLS[$SLURM_ARRAY_TASK_ID]}
DATA_ROOT="/home/dongwookim/final_SBC/data"
RESULT_ROOT="/home/dongwookim/homer/result"

echo "=========================================================="
echo "Starting HOMER Motif Analysis for: $CURRENT_CELL"
echo "=========================================================="

INPUT_BED="${DATA_ROOT}/${CURRENT_CELL}/${CURRENT_CELL}_EZH2_for_HOMER.bed"
OUTPUT_DIR="${RESULT_ROOT}/${CURRENT_CELL}/HOMER_Results"

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$INPUT_BED" ]; then
    echo "Error: BED file not found at $INPUT_BED"
    exit 1
fi

# ==========================================
# 4. HOMER 실행
# ==========================================
perl "$HOMER_EXEC" "$INPUT_BED" hg38 "$OUTPUT_DIR" -size given -p 8 -mask

echo "HOMER Analysis Finished for $CURRENT_CELL"