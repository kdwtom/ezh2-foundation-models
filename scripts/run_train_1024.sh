#!/bin/bash
#SBATCH --job-name=dnabert2_1024_gcdecile
#SBATCH --output=logs/dnabert2_1024_gcdecile_%j.out
#SBATCH --error=logs/dnabert2_1024_gcdecile_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# ==========================================================
# 0. 로그 폴더 생성
# ==========================================================
mkdir -p logs

echo "=============================================="
echo "🚀 DNABERT2 Fine-tuning Job Start"
echo "🆔 Job ID: $SLURM_JOB_ID"
echo "🖥  Node  : $SLURM_NODELIST"
echo "⏰ Time   : $(date)"
echo "=============================================="

# ==========================================================
# 1. 환경 설정 (conda activate 대신 절대경로 + PATH 설정)
# ==========================================================
PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH

# ==========================================================
# 2. Scratch 공간 사용 (HPC 필수)
# ==========================================================
SCRATCH_DIR="/mnt/hpcscratch/$USER/dnabert2_${SLURM_JOB_ID}"
HF_CACHE="/mnt/hpcscratch/$USER/hf_cache"

mkdir -p $SCRATCH_DIR
mkdir -p $HF_CACHE

export OUTPUT_SCRATCH=$SCRATCH_DIR
export HF_HOME=$HF_CACHE
export TRANSFORMERS_CACHE=$HF_CACHE
export HUGGINGFACE_HUB_CACHE=$HF_CACHE
export HF_HUB_DISABLE_TELEMETRY=1

# ==========================================================
# 3. Torch / FlashAttention 안정화 옵션
# ==========================================================
export TOKENIZERS_PARALLELISM=false
export FLASH_ATTENTION_FORCE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_LAUNCH_BLOCKING=0

# ==========================================================
# 4. GPU 상태 출력
# ==========================================================
echo "========== GPU Info =========="
nvidia-smi
echo "================================"

# ==========================================================
# 5. 학습 실행
# ==========================================================
cd /home/dongwookim/COGS181/processing_code/

echo "🚀 Training Start..."
${PYTHON} train_baseline_1024.py

# ==========================================================
# 6. 결과 복사
# ==========================================================
echo "💾 Copying best model back to home..."

FINAL_DIR="../models/dnabert2_1024_gcdecile"
mkdir -p $FINAL_DIR

if [ -d "$SCRATCH_DIR/best_model" ]; then
    cp -r $SCRATCH_DIR/best_model $FINAL_DIR/
    echo "✅ Model copied successfully."
else
    echo "⚠️ best_model directory not found!"
fi

# ==========================================================
# 7. Scratch 정리
# ==========================================================
rm -rf $SCRATCH_DIR

echo "=============================================="
echo "🎉 Job Finished Successfully"
echo "⏰ End Time: $(date)"
echo "=============================================="