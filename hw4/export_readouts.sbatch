#!/bin/bash
#SBATCH --job-name=hw4-readouts
#SBATCH --partition=interactive
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --account=aikyamlab
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/rbc5xp/visual-readout/hw4/readouts.%j.log
# HW4: read-outs of the 12 default regions in 4 conditions for the static site. Submit from the repo root.
source ~/.bashrc
cd "$SLURM_SUBMIT_DIR"
exec /home/rbc5xp/.conda/envs/nnedit/bin/python hw4/export_readouts.py
