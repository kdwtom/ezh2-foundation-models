#!/bin/bash
#SBATCH --job-name=test_dnabert
#SBATCH --output=logs/test_dnabert_%j.out
#SBATCH --error=logs/test_dnabert_%j.err
#SBATCH --partition=compute           # 🔥 클러스터에 맞게 수정
#SBATCH --gres=gpu:1
#SBATCH --nodelist=node044
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

echo "==== ENV DUMP ===="
env | grep -i ssl
env | grep -i fips
echo "=================="

echo "==== PYTHON SSL LINK ===="
ldd $(which python) | grep -E "ssl|crypto"
echo "=========================="

echo "==== KERNEL FIPS MODE ===="
cat /proc/sys/crypto/fips_enabled
echo "=========================="


echo "==== WHICH PYTHON ===="
which python

echo "==== CONDA PREFIX ===="
echo $CONDA_PREFIX

echo "==== LD_LIBRARY_PATH ===="
echo $LD_LIBRARY_PATH

echo "======================================"
echo "🚀 Job Start"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Time: $(date)"
echo "======================================"

# -------------------------------------------------
# 0️⃣ 로그 폴더 생성
# -------------------------------------------------
mkdir -p logs

# -------------------------------------------------
# 1️⃣ Conda 환경 활성화
# -------------------------------------------------
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dnabert2   # 🔥 네 환경 이름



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




# -------------------------------------------------
# 4️⃣ 디버깅용 OpenSSL 확인
# -------------------------------------------------
echo "Python path: $(which python)"
echo "Checking OpenSSL linkage:"
ldd $(which python) | grep ssl

echo "nvidia-smi:"
nvidia-smi

# -------------------------------------------------
# 5️⃣ 실행
# -------------------------------------------------
echo "Running test_mutbert.py..."
python test_dnabert.py

rm -rf $SCRATCH_DIR

echo "======================================"
echo "🎉 Job Finished"
echo "Time: $(date)"
echo "======================================"