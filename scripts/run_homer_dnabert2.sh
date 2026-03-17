#!/bin/bash
#SBATCH --job-name=HOMER_DNABERT2
#SBATCH --output=logs/homer_dnabert_%j.out
#SBATCH --error=logs/homer_dnabert_%j.err
#SBATCH --time=04:00:00             
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# ==========================================
# 1. HOMER가 설치된 Conda 환경 활성화
# ==========================================
source /home/dongwookim/miniconda3/etc/profile.d/conda.sh
conda activate alphagenome

# ==========================================
# 2. HOMER 실행 파일 찾기 (FASTA 전용)
# ==========================================
# 💡 BED용인 findMotifsGenome.pl 대신, 서열 전용인 findMotifs.pl을 찾습니다.
HOMER_EXEC=$(find $CONDA_PREFIX -name "findMotifs.pl" | head -n 1)

if [ -z "$HOMER_EXEC" ]; then
    echo "❌ Error: findMotifs.pl을 찾을 수 없습니다. HOMER 설치를 다시 확인해주세요."
    exit 1
fi

echo "✅ Found HOMER at: $HOMER_EXEC"

# ==========================================
# 3. 데이터 설정 및 폴더 생성
# ==========================================
echo "=========================================================="
echo "Starting HOMER Motif Analysis for DNABERT-2 High Confidence Sequences"
echo "=========================================================="

# 💡 분석할 FASTA 파일 경로 (아래에서 파이썬으로 이 파일을 만드는 법을 알려드릴게요)
TARGET_FASTA="../data/processed/seq_512/dnabert2_high_conf_positive.fasta"  # 모델이 확신한 Peak 서열
BG_FASTA="../data/processed/seq_512/dnabert2_high_conf_negative.fasta"      # 모델이 확신한 Non-Peak 서열 (Background)
OUTPUT_DIR="../models/dnabert2_baseline/HOMER_Results"

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$TARGET_FASTA" ] || [ ! -f "$BG_FASTA" ]; then
    echo "❌ Error: FASTA files not found. Please generate them first."
    exit 1
fi

# ==========================================
# 4. HOMER 실행 (FASTA 모드)
# ==========================================
# 💡 게놈 버전(hg38) 대신 'fasta' 키워드를 사용하고, -fasta 옵션으로 Background를 직접 지정합니다.
perl "$HOMER_EXEC" "$TARGET_FASTA" fasta "$OUTPUT_DIR" -fasta "$BG_FASTA" -p 8

echo "🎉 DNABERT-2 HOMER Analysis Finished!"