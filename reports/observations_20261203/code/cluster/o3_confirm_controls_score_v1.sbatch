#!/bin/bash
#SBATCH --job-name=obs-o3-confirm-controls-score
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
env/bootstrap/bin/python -u cluster/o3_confirm_controls_score_v1.py
