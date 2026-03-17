#!/bin/bash
#SBATCH --job-name=extract_fasta_db2
#SBATCH --output=logs/fasta_db2_%j.out
#SBATCH --error=logs/fasta_db2_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1          # GPU 1대 사용
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:30:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dnabert2

python extract_fasta_dnabert2.py