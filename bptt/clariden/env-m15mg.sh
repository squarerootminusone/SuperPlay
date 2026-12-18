# As env-m15.sh, on NablaEngine m15 (f158abe) with its contact-margin fix (feat/margin-planebox eaea848: the plane-box
# contact test and the replay take the margin), for task.hand_margin.
source "$(dirname "${BASH_SOURCE[0]}")/env-m15.sh"
export HP_ENGINE=$R2/engines/ne-f158abe-mg
export PYTHONPATH=$R2/NablaPO-mem/src:$HP_ENGINE/src:$HP_CODE
export DK_CACHE_DIR=$R2/cache/dk-f158abe-mg
