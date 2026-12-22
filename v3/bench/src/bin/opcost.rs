use rayon::prelude::*;
use rayon_scan::ScanParallelIterator;
use std::{hint::black_box, time::Instant};
fn main() {
    // calibrate: iterations of a dependent multiply per ns
    let spin = |k: u64| { let mut x = black_box(3u64); for _ in 0..k { x = black_box(x.wrapping_mul(0x9E3779B97F4A7C15)); } x };
    for _ in 0..50 { spin(100_000); }
    let t = Instant::now(); spin(5_000_000); let per = t.elapsed().as_nanos() as f64 / 5e6;
    let v: Vec<u64> = (0..100_000).collect();
    for ns in [0u64, 25, 100, 250, 500, 1000, 2500] {
        let k = (ns as f64 / per) as u64;
        let mut ts: Vec<f64> = (0..41).map(|_| { let t = Instant::now();
            black_box(v.par_iter().copied().scan(|a, b| { black_box(spin(k)); a + b }, 0).collect::<Vec<_>>());
            t.elapsed().as_secs_f64() * 1e3 }).collect();
        ts.sort_by(f64::total_cmp);
        println!("op {ns}ns|{:.3}", ts[20]);
    }
}
