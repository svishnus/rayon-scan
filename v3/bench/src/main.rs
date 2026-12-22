use ndarray::Array2;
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

type M2 = [f64; 4];
fn m2mul(a: &M2, b: &M2) -> M2 {
    [a[0]*b[0]+a[1]*b[2], a[0]*b[1]+a[1]*b[3], a[2]*b[0]+a[3]*b[2], a[2]*b[1]+a[3]*b[3]]
}

fn main() {
    let filter: Option<String> = std::env::args().nth(1);
    let want = |name: &str| filter.as_deref().map_or(true, |f| f.split(";").any(|f| name.contains(f)));
    let out = |name: &str, t: f64| println!("{name}|{t:.4}");

    // u64 add, indexed / unindexed / uncached
    for &(n, reps, ml, label) in &[
        (10_000usize, 801usize, 100usize, "10k,min_len100"),
        (100_000, 401, 1, "100k"),
        (1_000_000, 201, 1, "1M"),
        (50_000_000, 15, 1, "50M"),
        (50_000_000, 15, 50_000_000 / 64, "50M,min_len n/64"),
    ] {
        let v: Vec<u64> = (0..n as u64).map(|i| i % 7).collect();
        let name = format!("add {label} scan");
        if want(&name) { out(&name, median_ms(reps, || v.par_iter().copied().with_min_len(ml).scan(|a, b| a + b, 0).collect::<Vec<_>>())); }
        let name = format!("add {label} unindexed");
        if want(&name) { out(&name, median_ms(reps, || v.par_iter().copied().with_min_len(ml).filter(|_| true).scan(|a, b| a + b, 0).collect::<Vec<_>>())); }
        let name = format!("add {label} uncached");
        if want(&name) { out(&name, median_ms(reps, || v.par_iter().copied().with_min_len(ml).scan_uncached(|a, b| a + b, 0).collect::<Vec<_>>())); }
    }
    {
        let v: Vec<M2> = (0..10_000_000).map(|i| { let x = (i % 13) as f64 * 1e-3; [1.0, x, -x, 1.0] }).collect();
        let id: M2 = [1.0, 0.0, 0.0, 1.0];
        if want("2x2 10M scan") { out("2x2 10M scan", median_ms(15, || v.par_iter().copied().scan(m2mul, id).collect::<Vec<_>>())); }
        if want("2x2 10M uncached") { out("2x2 10M uncached", median_ms(15, || v.par_iter().copied().scan_uncached(m2mul, id).collect::<Vec<_>>())); }
    }
    {
        let d = 64;
        let m: Vec<Array2<f64>> = (0..2000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        let id = Array2::<f64>::eye(d);
        if want("64x64 2k scan") { out("64x64 2k scan", median_ms(21, || m.par_iter().cloned().scan(|a, b| a.dot(b), id.clone()).collect::<Vec<_>>())); }
        if want("64x64 2k unindexed") { out("64x64 2k unindexed", median_ms(21, || m.par_iter().cloned().filter(|_| true).scan(|a, b| a.dot(b), id.clone()).collect::<Vec<_>>())); }
        if want("64x64 2k uncached") { out("64x64 2k uncached", median_ms(21, || m.par_iter().cloned().scan_uncached(|a, b| a.dot(b), id.clone()).collect::<Vec<_>>())); }
    }
    {
        let b: Vec<Box<u64>> = (0..2_000_000u64).map(|i| Box::new(i % 7)).collect();
        if want("Box 2M scan") { out("Box 2M scan", median_ms(21, || b.par_iter().cloned().scan(|a, b| Box::new(**a + **b), Box::new(0u64)).collect::<Vec<_>>())); }
        if want("Box 2M unindexed") { out("Box 2M unindexed", median_ms(21, || b.par_iter().cloned().filter(|_| true).scan(|a, b| Box::new(**a + **b), Box::new(0u64)).collect::<Vec<_>>())); }
    }
}
