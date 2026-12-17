#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:08:00
#SBATCH --job-name=fourdrop
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# When the policies of the 4 h runs drop the tool (tools/droptime.py), and the training signal in their logs.
C=$(readlink -f /scratch/misterka/p2p-check-20261217/code_four); source $C/bptt/lyra/env-m15.sh; cd $HP_CODE
Q=$R/runs/four_rec; python tools/droptime.py $Q/h4_base_s0 $Q/h4_base_s1 $Q/h4_near_s0 $Q/h4_near_s1
echo DONE
