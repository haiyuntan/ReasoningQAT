#!/bin/bash
#SBATCH --job-name=obs-o3-replicate-prep
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
env/train/bin/python -u observation_p0_p6/scripts/prepare_o3_replicate_candidates_v1.py
env/train/bin/python -u observation_p0_p6/scripts/prepare_o3_replicate_control_packet_v1.py
