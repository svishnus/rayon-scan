# Benchmark assets for the PR on top of #6

Charts, data and harness behind the numbers in the PR that replaces #5.

- `stages-{light,dark}.png`: time relative to `main` as each commit is added.
- `vs-main-{light,dark}.png`: this PR vs. `main` on every workload, with per-round ranges.
- `data/stages.txt`: per-commit run, 3 rounds, stage order rotated each round.
  Revisions: `3e0f1fc` = main, `2a25496` = + consume_iter, `61b0ea4` = + phase-2 min_len,
  `a4e608b` = + parallel offsets, `292c1ac` = + parallel drop.
- `data/final.txt`: `main` vs. the PR head, 5 alternating rounds (`zip` = the PR's code).
- `data/consume_iter.txt`: PR head vs. PR head without the consume_iter commit (`noc1`), 8 rotated rounds.
- `data/matmul2x2.txt`, `data/uncached.txt`: dedicated 10- and 8-round checks of 2x2 matmul and cheap
  `scan_uncached`, including builds without single changes (`unc_noci`, `unc_seqoff`).
- `data/consume_iter_unindexed.txt`: the unindexed folder's `consume_iter` with input through `flat_map_iter`
  (`filter` calls `consume` per item, so the rows above never reach it). `head` = `382a8b0`, `noc` = `382a8b0`
  without `ScanP1Folder::consume_iter`; 12 rounds, the order swapped each round; rayon 1.8.1.
  The `filter` rows are controls. Harness: `bench/src/bin/fmi.rs` (`cargo run --release --bin fmi`).
- Line format: `revision|round|workload|ms`, each value the median of 15–801 runs.
- `results.csv`: per-stage medians and the final speedup. `plot.py` renders the charts (`uv run plot.py`).
- `bench/`: the harness. Point `bench/Cargo.toml` at a checkout of the revision to measure, then
  `cargo run --release [filter]`.

Machine: Apple M4 Pro (10 performance + 4 efficiency cores), 14 rayon threads, Rust 1.96.1, on AC power.
