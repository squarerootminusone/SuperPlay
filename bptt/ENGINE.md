# Engine

The simulator is NablaEngine from `squarerootminusone/NablaEngine` (a public fork of sailab-ai/NablaEngine since
15 Dec 2026). These rounds use `legacy/p2p-objects` (`92cd9780e2b935dd345d42e1f10b4cde85f7c248`): public e1ec350
with the nabla-objects patches 0001-0018, the per-world step 0101 and the P2P-objects patches 0102-0110. Until
15 Dec 2026 those patches lived here in `engine_patches/`; they are now commits of that repo, and the build of this
commit is byte-identical to the old patched checkout (`R2/NablaEngine`).

On Clariden it is built into `R2/engines/ne-92cd9780e2b9` from the mirror, and `R2/env.sh` points `HP_ENGINE`,
`PYTHONPATH` and its own kernel cache (`R2/cache/dk-92cd9780e2b9`) there:

    export NABLAENGINE_MIRROR=/iopsstor/scratch/cscs/paulmist/NablaEngine.git
    bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) <full sha> <new dir>

Every job header logs the engine commit (`engine=sha ...`, from `$HP_ENGINE/ENGINE_COMMIT`). Note: on legacy/p2p*
an unset DK_FP64 means float64 (the jobs set DK_FP64=0); on the repo's main it means float32.

Engine changes go to that repo as a `feat/<name>` branch, not as patch files here.
