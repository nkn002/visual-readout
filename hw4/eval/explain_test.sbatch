#!/bin/bash
#SBATCH --job-name=hw4-explain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --account=aikyamlab
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/rbc5xp/visual-readout/hw4/explain.%j.log
# HW4 step 2: unaligned-NLA and MapNLA explanations of the 1,000 test regions. Submit from the repo root.
source ~/.bashrc
cd "$SLURM_SUBMIT_DIR"
exec /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/eval/explain_test.py --check-maps
