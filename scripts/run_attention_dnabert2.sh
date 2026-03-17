#!/bin/bash
#SBATCH --job-name=attdb2
#SBATCH --output=logs/attdb2_%j.out
#SBATCH --error=logs/attdb2_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:1          # GPU 1대 사용
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:30:00

source ~/miniconda3/etc/profile.d/conda.sh

PYTHON=/home/dongwookim/miniconda3/envs/dnabert2/bin/python3
export PATH=/home/dongwookim/miniconda3/envs/dnabert2/bin:$PATH


${PYTHON} plot_attention_dnabert2.py