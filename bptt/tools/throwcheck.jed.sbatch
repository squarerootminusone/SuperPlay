#!/bin/bash
#SBATCH --account=vilab --qos=serial --partition=standard
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=72 --mem=100G
#SBATCH --time=00:28:00 --job-name=throwcheck --output=/scratch/misterka/p2p-throw/logs/%x-%j.out
# MuJoCo C only, no GPU. PART=quick|toss, ONLY=<part of a job name>
# Submit from the Mac: cbatch --cluster Jed --desc "what it is for" --eta 25m --dir /scratch/misterka/p2p-throw/bptt \
#   --export=ALL,PART=toss,ONLY=catch tools/<this file>      (Jed refuses --mem=0)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd /scratch/misterka/p2p-throw/bptt
/scratch/misterka/nabla-hoi-20261209/venv/bin/python tools/throwcheck.py --part ${PART:-toss} --only "${ONLY:-}" --out /scratch/misterka/p2p-throw/out/$SLURM_JOB_ID
