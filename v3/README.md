# Benchmarks on a 2-socket Xeon

`main` (`3e0f1fc`) vs. the PR (`8d987df`) at 14, 40, 80 and 160 rayon threads.

Machine: 2x Intel Xeon Platinum 8380 (80 cores, 160 hardware threads, 2 NUMA nodes), 125 GB RAM,
Ubuntu 24.04, Rust 1.100.1, rayon 1.12.0, `performance` CPU governor. Threads are pinned with `numactl`:
14 and 40 threads on one socket, 80 on every core, 160 on every hardware thread.

- `speedup-{light,dark}.png`, `results.csv`: every workload, from `data/sweep.txt` (6 rounds, order swapped each round).
- `scaling-{light,dark}.png`: time per scan by thread count, same data.
- `stages-{light,dark}.png`, `stages.csv`: one build per commit, from `data/stages.txt` (6 rounds, order rotated).
- `data/sweep-before-fix.txt`: the same sweep for `382a8b0`, before `8d987df`, built with the default codegen units.
  Its unindexed rows at 14 and 40 threads are up to 13% slower than `main`. That comes from code layout: it goes
  away with `codegen-units = 1`, which every other run here uses.
- `data/opcost.txt`: how the 50 ns threshold in `8d987df` was chosen. A scan of 100k items with an op of a given cost.
  Lines are `threads|mode|op|ms`: mode `0` goes parallel after 50 us, `1000000000` always stays sequential.
  Measured with a build that read the threshold from an environment variable; `bench/src/bin/opcost.rs` is the workload.
- Line format elsewhere: `threads|rev|round|workload|ms`, each value the median of 15-801 runs.
- `bench/`: the harness, `run.sh`: the run order. `uv run plot.py` renders the charts.
