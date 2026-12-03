#!/bin/bash
#SBATCH --job-name=obs-o3-controls-analysis
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
env/train/bin/python -u observation_p0_p6/scripts/analyze_o3_controls_v1.py
