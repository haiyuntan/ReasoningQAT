#!/bin/bash
#SBATCH --job-name=obs-o3-o4-capacity
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
env/train/bin/python -u observation_p0_p6/scripts/audit_o3_o4_remaining_capacity_v1.py
