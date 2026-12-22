# env-m18.sh (NablaEngine m18 bbb7741 and its speed switches) with the hand's box-box and capsule-box pairs computed in
# the split forward's batched collision kernel (DK_DEFER_BOX=1), which also puts every world's contacts in a fixed
# (pair, slot) order. Without it the order follows the compiled collision code, so any edit of that code changes the
# results' last digits; with it the results are the same as the sorted fused forward's, bit for bit, and an update is 12%
# faster at 1,024 worlds (0.1723 against 0.1958 s; SuperPlay branch xspeed, bptt/notes/xmimic_speed_results_20261220.md).
# Not bitwise equal to env-m18.sh (the solver's rows come in another order). The P2P default from 20 Dec 2026 (Paul);
# env-m18.sh stays for the runs that used it. Arms also set learner.window.remat=true|task.remat_names=true|%XLA=cbw.
source "$(dirname "${BASH_SOURCE[0]}")/env-m18.sh"
export DK_DEFER_BOX=1
