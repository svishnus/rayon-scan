#!/bin/bash
# Reproduces data/sweep.txt and data/stages.txt. Lines: threads|rev|round|workload|ms
# Usage: ./run.sh <dir>, where <dir>/<rev>/bench is a copy of bench/ built with
# `cargo build --release --locked`, next to a rayon-scan checkout of that revision.
# CPU lists assume 2 sockets with even CPUs on socket 0 and 80-159 as SMT siblings.
set -eo pipefail
B=$1; O=$(dirname "$0")/data
MAIN=3e0f1fc; PR=8d987df
one() { # threads rev round filter output
  case $1 in
    14) cpus=$(seq -s, 0 2 26);; 40) cpus=$(seq -s, 0 2 78);;
    80) cpus=0-79;; 160) cpus=0-159;;
  esac
  RAYON_NUM_THREADS=$1 numactl --physcpubind=$cpus "$B/$2/bench/target/release/scanbench" ${4:+"$4"} |
    sed "s/^/$1|$2|$3|/" >> "$O/$5.txt"
}
T=(14 40 80 160)
for round in 1 2 3 4 5 6; do for k in 0 1 2 3; do
  if (( round % 2 )); then revs="$MAIN $PR"; else revs="$PR $MAIN"; fi
  for r in $revs; do one ${T[(k + round) % 4]} $r $round "" sweep; done
done; done
C=(3e0f1fc 2a25496 61b0ea4 a4e608b 382a8b0 8d987df)
W="10k,min_len100 scan;add 100k scan;add 1M ;2x2 10M scan;64x64 2k scan;Box 2M scan"
for round in 1 2 3 4 5 6; do for t in 14 160; do for k in 0 1 2 3 4 5; do
  one $t ${C[(k + round) % 6]} $round "$W" stages
done; done; done
