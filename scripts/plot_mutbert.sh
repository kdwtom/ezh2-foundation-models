#!/bin/bash
#SBATCH --job-name=plot_mutbert
#SBATCH --output=logs/mut_%j.out
#SBATCH --error=logs/mut_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1          # GPU 1대 사용
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:30:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dnabert2

python plot_mutbert.py