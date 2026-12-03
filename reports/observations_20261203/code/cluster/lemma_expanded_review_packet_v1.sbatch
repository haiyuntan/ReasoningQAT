#!/bin/bash
#SBATCH --job-name=obs-lemma-review-packet
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:1
set -euo pipefail
cd /public_hw/home/ias_qling/tanhy/ResoningQAT
source cluster/environment.sh
env/bootstrap/bin/python -u observation_p0_p6/scripts/select_lemma_expanded_review_v1.py
