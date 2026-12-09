#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0
#
# Self-requeueing training job. 20 minutes before the time limit Slurm sends USR1 to this shell; it is forwarded
# to the trainer, which checkpoints and exits with code 99; the job then requeues itself and resumes from
# <out>/last. Adapt partition / account / GPU type to your cluster.
#
#   sbatch recipes/slurm/train.sbatch --config configs/paper/qwen2-audio/optio_original_sft.yaml
#SBATCH --job-name=optio-train
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --signal=B:USR1@1200
echo "[$(date)] job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname): $*"
python -u -m optio.train "$@" &
PID=$!
trap 'echo "[$(date)] USR1: asking the trainer to checkpoint"; kill -USR1 $PID' USR1
wait $PID; RC=$?
if [ $RC -gt 128 ]; then wait $PID; RC=$?; fi   # wait was interrupted by the trap
echo "[$(date)] trainer exited with $RC"
if [ $RC -eq 99 ]; then
  scontrol requeue "$SLURM_JOB_ID"
fi
exit $RC
