#!/bin/bash
#SBATCH --job-name=vr-qwenvl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --account=aikyamlab
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=data/db/model_server.%j.log
# Qwen2.5-VL-7B-Instruct plus the frozen NLA (AV and AR) for the viewer: about 42 GB of weights, so one 48 GB A6000.
# Submit from the repo root:
#   sbatch scripts/model_server.sbatch
# Without HW4's read-out (fits a 24 GB GPU):
#   sbatch -p interactive --gres=gpu:rtx_3090:1 --mem=26G scripts/model_server.sbatch --no-nla
# Then watch data/db/model_server.<jobid>.log; the backend picks up data/db/model_server.url by itself.
source ~/.bashrc
cd "$SLURM_SUBMIT_DIR"
mkdir -p data/db
exec /home/rbc5xp/.conda/envs/nnedit/bin/python scripts/model_server.py --port 8100 "$@"
