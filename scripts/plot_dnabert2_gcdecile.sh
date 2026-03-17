#!/bin/bash
#SBATCH --job-name=plot_dnabert2_total
#SBATCH --output=logs/dnabert2_total_%j.out
#SBATCH --error=logs/dnabert2_total_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1          # GPU 1대 사용
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:30:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dnabert2

python plot_dnabert2_total.py