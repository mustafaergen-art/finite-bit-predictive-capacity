#!/bin/bash
# Stage 4 v4: both checkpoints quantized in one run; v3 seeds, LRs, budgets and split.
# One GPU process at a time (three in parallel exhausted the 7.4 GB of RAM and hung
# the machine). One chunk per (source, n); finished chunks are skipped on relaunch.
cd /home/m/fbpc
export LD_LIBRARY_PATH=/usr/local/cuda/targets/sbsa-linux/lib
P=stage4_final_parts
mkdir -p $P
chunk() {   # tag, then fbpc_stage4.py arguments
    tag=$1; shift
    [ -f $P/$tag.done ] && return
    venv/bin/python fbpc_stage4.py "$@" --checkpoint both --save-dir stage4_final_weights \
        --out $P/$tag.csv 2>&1 | grep --line-buffered -v -i -E 'warn|^- |^The following list|No published PyTorch' > $P/$tag.log
    [ -f $P/${tag}_summary.csv ] && touch $P/$tag.done
    sync
}
for n in 10000 100000 1000000; do
    for si in 0 1 2; do
        chunk main_src${si}_n$n --sources $si --ns $n --lr-of 64=1e-4 32=5e-4
    done
done
for si in 0 1 2; do
    chunk lr25_src${si}_n1000000 --sources $si --ns 1000000 --widths 64 --lr-of 64=2.5e-4
done
echo ALLDONE > $P/ALLDONE
