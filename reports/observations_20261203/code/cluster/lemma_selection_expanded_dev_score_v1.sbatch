#!/bin/bash
#SBATCH --job-name=obs-lemma-expand-p0
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
env/train/bin/python -u observation_p0_p6/scripts/score_lemma_selection_expanded_dev_v1.py
env/bootstrap/bin/python -u observation_p0_p6/scripts/analyze_lemma_expanded_common_support_v1.py
