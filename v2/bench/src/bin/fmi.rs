use rayon::prelude::*;
use rayon_scan::ScanParallelIterator;
use std::hint::black_box;
use std::time::Instant;

fn median_ms<R>(reps: usize, mut f: impl FnMut() -> R) -> f64 {
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[reps / 2]
}

fn main() {
    let filter: Option<String> = std::env::args().nth(1);
    let want = |name: &str| filter.as_deref().map_or(true, |f| name.contains(f));
    let out = |name: &str, t: f64| println!("{name}|{t:.4}");
    let add = |a: &u64, b: &u64| a + b;

    for &(n, reps, ml, label) in &[
        (10_000usize, 801usize, 100usize, "10k,min_len100"),
        (100_000, 401, 1, "100k"),
        (1_000_000, 201, 1, "1M"),
        (50_000_000, 15, 1, "50M"),
    ] {
        let v: Vec<u64> = (0..n as u64).map(|i| i % 7).collect();
        let total: u64 = v.iter().sum();
        let fmi = || v.par_iter().copied().with_min_len(ml).flat_map_iter(std::iter::once).scan(add, 0).collect::<Vec<_>>();
        let chunked = || v.par_chunks(1024).flat_map_iter(|c| c.iter().copied()).scan(add, 0).collect::<Vec<_>>();
        let filt = || v.par_iter().copied().with_min_len(ml).filter(|_| true).scan(add, 0).collect::<Vec<_>>();
        assert_eq!(fmi().last().copied(), Some(total));
        assert_eq!(chunked().last().copied(), Some(total));
        let name = format!("add {label} fmi");
        if want(&name) { out(&name, median_ms(reps, fmi)); }
        if label != "10k,min_len100" {
            let name = format!("add {label} chunks1024-fmi");
            if want(&name) { out(&name, median_ms(reps, chunked)); }
        }
        if label == "1M" {
            let name = format!("add {label} filter (control)");
            if want(&name) { out(&name, median_ms(reps, filt)); }
        }
    }
    {
        let b: Vec<Box<u64>> = (0..2_000_000u64).map(|i| Box::new(i % 7)).collect();
        let total: u64 = b.iter().map(|x| **x).sum();
        let op = |a: &Box<u64>, b: &Box<u64>| Box::new(**a + **b);
        let fmi = || b.par_iter().cloned().flat_map_iter(std::iter::once).scan(op, Box::new(0u64)).collect::<Vec<_>>();
        let chunked = || b.par_chunks(1024).flat_map_iter(|c| c.iter().cloned()).scan(op, Box::new(0u64)).collect::<Vec<_>>();
        let filt = || b.par_iter().cloned().filter(|_| true).scan(op, Box::new(0u64)).collect::<Vec<_>>();
        assert_eq!(fmi().last().map(|x| **x), Some(total));
        assert_eq!(chunked().last().map(|x| **x), Some(total));
        if want("Box 2M fmi") { out("Box 2M fmi", median_ms(21, fmi)); }
        if want("Box 2M chunks1024-fmi") { out("Box 2M chunks1024-fmi", median_ms(21, chunked)); }
        if want("Box 2M filter (control)") { out("Box 2M filter (control)", median_ms(21, filt)); }
    }
}
