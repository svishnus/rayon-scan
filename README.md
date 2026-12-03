# Benchmark assets for the `perf/scan` PR

Charts, data and harness behind the performance numbers in the PR.

- `stages-{light,dark}.png`: scan time relative to `main` as each change is added.
- `vs-sequential-{light,dark}.png`: speedup over sequential `Iterator::scan`, `main` vs. the PR.
- `raw.txt`: one line per measurement, `stage|round|workload|sequential_ms|parallel_ms`
  (stages: `main`, `c1` = 66ce25e, `c2` = 86273fd, `c3` = d8ef8c5, `c4` = f9b8901).
  Each value is a median of 11-201 runs; 3 rounds with the stage order rotated each round.
- `results.csv`: medians across rounds, plus the max-min spread per stage.
- `plot.py`: renders the charts from `results.csv` (`uv run plot.py`).
- `bench/`: the harness. Point `bench/Cargo.toml` at a checkout of the revision to measure, then
  `cargo run --release -- plot`. (`orig.rs`/`v2.rs` are earlier prototypes used by other modes.)

Machine: Apple M4 Pro (10 performance + 4 efficiency cores), 14 rayon threads, Rust 1.96.1.
