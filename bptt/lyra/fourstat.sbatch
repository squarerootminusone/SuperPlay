#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:10:00
#SBATCH --job-name=fourstat
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# After the 4 h runs: the default's policies at the friction setup's friction and the reverse, the 20 s rule (stat56.py) and
# the time per goal (goaltime.py) of every recording.
set -uo pipefail
C=$(readlink -f /scratch/misterka/p2p-check-20261217/code_four); source $C/bptt/lyra/env-m15.sh; cd $HP_CODE
Q=$R/runs/four_rec; X=$R/runs/four_swap; mkdir -p $X; echo "start $(date +%T) $(hostname) code=$(cat $C/COMMIT)"
N="h4_base_s0 h4_base_s1 h4_fric_s0 h4_fric_s1 h4_near_s0 h4_near_s1 h4_p2p_s0 h4_p2p_s1"
python tools/goaltime.py 15 $(for n in $N; do echo $Q/$n; done)
for n in $N; do python tools/stat56.py $Q $n > $X/stat_$n.txt 2>&1; done &
P=$!
for s in 0 1; do
  python tools/record.py rollout $R/runs/four/h4_base_s$s $X/base_s${s}_mu05 --envs 256 --seed 1 --pick $(seq -s ' ' 0 255) --set task.mu_rest=0.5 > $X/base_s$s.log 2>&1
  python tools/record.py rollout $R/runs/four/h4_fric_s$s $X/fric_s${s}_mu10 --envs 256 --seed 1 --pick $(seq -s ' ' 0 255) --set task.mu_rest=0 > $X/fric_s$s.log 2>&1
done
rm -f $X/*/model_e*.mjb; wait $P; cat $X/stat_h4_*.txt
for n in base_s0_mu05 base_s1_mu05 fric_s0_mu10 fric_s1_mu10; do python tools/stat56.py $X $n || tail -3 $X/${n%_mu*}.log; done
echo "FOURSTAT_DONE $(date +%T)"
