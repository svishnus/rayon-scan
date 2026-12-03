mod orig;
mod v2;

use ndarray::Array2;
use rayon::prelude::*;
use rayon_scan::ScanParallelIterator;
use std::hint::black_box;
use std::time::Instant;

fn median_time<R>(reps: usize, mut f: impl FnMut() -> R) -> f64 {
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_secs_f64()
        })
        .collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[reps / 2]
}

fn ms(x: f64) -> String { format!("{:8.3}ms", x * 1e3) }

fn breakdown<T: Send + Sync, P: Fn(&T, &T) -> T + Send + Sync>(
    label: &str, reps: usize, mk: impl Fn() -> (Vec<T>, [f64; 4], usize),
) {
    let mut runs: Vec<([f64; 4], usize)> = (0..reps).map(|_| { let (o, t, k) = mk(); black_box(o); (t, k) }).collect();
    runs.sort_by(|a, b| a.0.iter().sum::<f64>().partial_cmp(&b.0.iter().sum::<f64>()).unwrap());
    let (t, k) = runs[reps / 2];
    let _ = std::marker::PhantomData::<P>;
    println!("  {label:<28} p1={} list->vec={} offsets={} p2+collect={}  chunks={k}",
        ms(t[0]), ms(t[1]), ms(t[2]), ms(t[3]));
}

fn add_suite(n: usize, reps: usize) {
    let v: Vec<u64> = (0..n as u64).map(|i| i % 7).collect();
    println!("== u64 add, n={n}  (threads={})", rayon::current_num_threads());
    let seq = median_time(reps, || v.iter().scan(0u64, |s, x| { *s += x; Some(*s) }).collect::<Vec<_>>());
    println!("  {:<28} {}", "sequential iter::scan", ms(seq));
    let par = median_time(reps, || v.par_iter().copied().scan(|a, b| a + b, 0).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "rayon-scan (default)", ms(par), seq / par);
    let par2 = median_time(reps, || v.par_iter().copied().with_min_len(n / 64).scan(|a, b| a + b, 0).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "rayon-scan (min_len n/64)", ms(par2), seq / par2);
    let a = median_time(reps, || v2::scan(v.par_iter().copied(), |a: &u64, b: &u64| a + b, 0, false).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "v2 (seq offsets)", ms(a), seq / a);
    let b = median_time(reps, || v2::scan(v.par_iter().copied(), |a: &u64, b: &u64| a + b, 0, true).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "v2 (par offsets)", ms(b), seq / b);
    for cpt in [1usize, 4] {
        let mut buf = v.clone();
        let t = median_time(reps, || { buf.copy_from_slice(&v); v2::par_scan_inplace(&mut buf, |a: &u64, b: &u64| a + b, cpt); });
        let copy = median_time(reps, || buf.copy_from_slice(&v));
        let want: Vec<u64> = v.iter().scan(0u64, |s, x| { *s += x; Some(*s) }).collect();
        buf.copy_from_slice(&v); v2::par_scan_inplace(&mut buf, |a: &u64, b: &u64| a + b, cpt);
        assert_eq!(buf, want);
        println!("  {:<28} {}  speedup={:.2}x (excl. refill copy)", format!("in-place slice, {cpt} chunk/thr"), ms(t - copy), seq / (t - copy));
    }
    let memcpy = median_time(reps, || v.clone());
    println!("  {:<28} {}", "(ref) Vec clone", ms(memcpy));
    breakdown::<u64, fn(&u64,&u64)->u64>("breakdown default", reps, || orig::scan_timed(v.par_iter().copied(), |a: &u64, b: &u64| a + b, 0));
    breakdown::<u64, fn(&u64,&u64)->u64>("v2 breakdown", reps, || v2::scan_timed(v.par_iter().copied(), |a: &u64, b: &u64| a + b, 0, true));
    breakdown::<u64, fn(&u64,&u64)->u64>("breakdown min_len n/64", reps, || orig::scan_timed(v.par_iter().copied().with_min_len(n / 64), |a: &u64, b: &u64| a + b, 0));
}

// 2x2 f64 matrix product: a typical "linear recurrence" scan element.
type M2 = [f64; 4];
fn m2mul(a: &M2, b: &M2) -> M2 {
    [a[0]*b[0]+a[1]*b[2], a[0]*b[1]+a[1]*b[3], a[2]*b[0]+a[3]*b[2], a[2]*b[1]+a[3]*b[3]]
}
fn m2_suite(n: usize, reps: usize) {
    let v: Vec<M2> = (0..n).map(|i| { let x = (i % 13) as f64 * 1e-3; [1.0, x, -x, 1.0] }).collect();
    let id: M2 = [1.0, 0.0, 0.0, 1.0];
    println!("== 2x2 f64 matmul, n={n}");
    let seq = median_time(reps, || v.iter().scan(id, |s, x| { *s = m2mul(s, x); Some(*s) }).collect::<Vec<_>>());
    println!("  {:<28} {}", "sequential iter::scan", ms(seq));
    let par = median_time(reps, || v.par_iter().copied().scan(m2mul, id).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "rayon-scan (default)", ms(par), seq / par);
    let b = median_time(reps, || v2::scan(v.par_iter().copied(), m2mul, id, true).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "v2 (par offsets)", ms(b), seq / b);
    for cpt in [1usize, 4] {
        let mut buf = v.clone();
        let t = median_time(reps, || { buf.copy_from_slice(&v); v2::par_scan_inplace(&mut buf, m2mul, cpt); });
        let copy = median_time(reps, || buf.copy_from_slice(&v));
        println!("  {:<28} {}  speedup={:.2}x (excl. refill copy)", format!("in-place slice, {cpt} chunk/thr"), ms(t - copy), seq / (t - copy));
    }
    breakdown::<M2, fn(&M2,&M2)->M2>("breakdown default", reps, || orig::scan_timed(v.par_iter().copied(), m2mul, id));
    breakdown::<M2, fn(&M2,&M2)->M2>("v2 breakdown", reps, || v2::scan_timed(v.par_iter().copied(), m2mul, id, true));
}

fn bigmat_suite(n: usize, d: usize, reps: usize) {
    let mk = || Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01);
    let v: Vec<Array2<f64>> = (0..n).map(|_| mk()).collect();
    let id = Array2::<f64>::eye(d);
    println!("== {d}x{d} ndarray f64 matmul, n={n}");
    let seq = median_time(reps, || v.iter().scan(id.clone(), |s, x| { *s = s.dot(x); Some(s.clone()) }).collect::<Vec<_>>());
    println!("  {:<28} {}", "sequential iter::scan", ms(seq));
    let par = median_time(reps, || v.par_iter().cloned().scan(|a, b| a.dot(b), id.clone()).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "rayon-scan (default)", ms(par), seq / par);
    let a = median_time(reps, || v2::scan(v.par_iter().cloned(), |a: &Array2<f64>, b: &Array2<f64>| a.dot(b), id.clone(), false).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "v2 (seq offsets)", ms(a), seq / a);
    let b = median_time(reps, || v2::scan(v.par_iter().cloned(), |a: &Array2<f64>, b: &Array2<f64>| a.dot(b), id.clone(), true).collect::<Vec<_>>());
    println!("  {:<28} {}  speedup={:.2}x", "v2 (par offsets)", ms(b), seq / b);
    breakdown::<Array2<f64>, fn(&Array2<f64>,&Array2<f64>)->Array2<f64>>("v2 breakdown", reps,
        || v2::scan_timed(v.par_iter().cloned(), |a: &Array2<f64>, b: &Array2<f64>| a.dot(b), id.clone(), true));
    breakdown::<Array2<f64>, fn(&Array2<f64>,&Array2<f64>)->Array2<f64>>("breakdown default", reps,
        || orig::scan_timed(v.par_iter().cloned(), |a: &Array2<f64>, b: &Array2<f64>| a.dot(b), id.clone()));
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if which == "p1iso" {
        // Phase-1-dominated configs with a pinned chunk count (min_len) so offsets cost is fixed.
        let d = 16;
        let v: Vec<Array2<f64>> = (0..20_000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        let t = median_time(31, || v.par_iter().cloned().with_min_len(20_000 / 56).scan(|a, b| a.dot(b), Array2::eye(d)).collect::<Vec<_>>());
        println!("16x16 n=20k min_len n/56  {}", ms(t));
        let v: Vec<u64> = (0..10_000_000u64).map(|i| i % 7).collect();
        let t = median_time(31, || v.par_iter().copied().with_min_len(10_000_000 / 56).scan(|a, b| a + b, 0).collect::<Vec<_>>());
        println!("u64 n=10M min_len n/56    {}", ms(t));
        let v: Vec<M2> = (0..10_000_000).map(|i| { let x = (i % 13) as f64 * 1e-3; [1.0, x, -x, 1.0] }).collect();
        let t = median_time(31, || v.par_iter().copied().with_min_len(10_000_000 / 56).scan(m2mul, [1.0,0.0,0.0,1.0]).collect::<Vec<_>>());
        println!("2x2 n=10M min_len n/56    {}", ms(t));
        return;
    }
    if which == "plot" {
        // name | sequential ms | parallel ms  (median of `reps`)
        let out = |name: &str, seq: f64, par: f64| println!("{name}|{:.4}|{:.4}", seq * 1e3, par * 1e3);
        for &(n, reps, ml) in &[(100_000usize, 201usize, 1usize), (1_000_000, 101, 1), (50_000_000, 11, 1), (50_000_000, 11, 50_000_000 / 64)] {
            let v: Vec<u64> = (0..n as u64).map(|i| i % 7).collect();
            let seq = median_time(reps, || v.iter().scan(0u64, |s, x| { *s += x; Some(*s) }).collect::<Vec<_>>());
            let par = median_time(reps, || v.par_iter().copied().with_min_len(ml).scan(|a, b| a + b, 0).collect::<Vec<_>>());
            let label = match (n, ml) { (100_000, _) => "u64 add, 100k".to_string(), (1_000_000, _) => "u64 add, 1M".into(), (_, 1) => "u64 add, 50M".into(), _ => "u64 add, 50M, with_min_len(n/64)".into() };
            out(&label, seq, par);
        }
        let v2: Vec<M2> = (0..10_000_000).map(|i| { let x = (i % 13) as f64 * 1e-3; [1.0, x, -x, 1.0] }).collect();
        let id2: M2 = [1.0, 0.0, 0.0, 1.0];
        let seq = median_time(11, || v2.iter().scan(id2, |s, x| { *s = m2mul(s, x); Some(*s) }).collect::<Vec<_>>());
        let par = median_time(11, || v2.par_iter().copied().scan(m2mul, id2).collect::<Vec<_>>());
        out("2x2 f64 matmul, 10M", seq, par);
        drop(v2);
        let d = 64;
        let m: Vec<Array2<f64>> = (0..2000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        let id = Array2::<f64>::eye(d);
        let seq = median_time(11, || m.iter().scan(id.clone(), |s, x| { *s = s.dot(x); Some(s.clone()) }).collect::<Vec<_>>());
        let par = median_time(11, || m.par_iter().cloned().scan(|a, b| a.dot(b), id.clone()).collect::<Vec<_>>());
        out("64x64 ndarray matmul, 2k", seq, par);
        let b: Vec<Box<u64>> = (0..2_000_000u64).map(|i| Box::new(i % 7)).collect();
        let seq = median_time(21, || b.iter().scan(Box::new(0u64), |s, x| { *s = Box::new(**s + **x); Some(s.clone()) }).collect::<Vec<_>>());
        let par = median_time(21, || b.par_iter().cloned().scan(|a, b| Box::new(**a + **b), Box::new(0u64)).collect::<Vec<_>>());
        out("Box<u64> add, 2M", seq, par);
        return;
    }
    if which == "boxes" {
        for &n in &[1_000usize, 4_000, 16_000, 64_000, 256_000, 2_000_000] {
            let v: Vec<Box<u64>> = (0..n as u64).map(|i| Box::new(i % 7)).collect();
            let reps = if n >= 1_000_000 { 21 } else { 201 };
            let t = median_time(reps, || v.par_iter().cloned().scan(|a, b| Box::new(**a + **b), Box::new(0u64)).collect::<Vec<_>>());
            let w: Vec<String> = (0..n).map(|i| format!("{}", i % 7)).collect();
            let t2 = median_time(reps, || w.par_iter().cloned().scan(|a, b| if a.len() > 8 { b.clone() } else { format!("{a}{b}") }, String::new()).collect::<Vec<_>>());
            println!("n={n:<8} Box<u64>={}  String={}", ms(t), ms(t2));
        }
        return;
    }
    if which == "dropcost" {
        // How long does dropping phase-1 data (2M boxes in ~k chunks) take on one thread?
        let mut ts = Vec::new(); let mut tp = Vec::new();
        for _ in 0..11 {
            let data: Vec<Vec<Box<u64>>> = (0..4000).map(|c| (0..500).map(|i| Box::new(c * 500 + i)).collect()).collect();
            let t = Instant::now(); drop(black_box(data)); ts.push(t.elapsed().as_secs_f64());
            let data: Vec<Vec<Box<u64>>> = (0..4000).map(|c| (0..500).map(|i| Box::new(c * 500 + i)).collect()).collect();
            let t = Instant::now(); data.into_par_iter().for_each(drop); tp.push(t.elapsed().as_secs_f64());
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap()); tp.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("drop 2M Box<u64> in 4000 chunks: sequential={} parallel={}", ms(ts[5]), ms(tp[5]));
        return;
    }
    if which == "hunt" {
        let reps = 21;
        let row = |name: &str, seq: Option<f64>, par: f64| match seq {
            Some(s) => println!("{name:<40} seq={} par={}", ms(s), ms(par)),
            None => println!("{name:<40} par={}", ms(par)),
        };
        // 1. large inline T (256 bytes): stresses moves in phase-1 consume_iter
        type Big = [u64; 32];
        let add_big = |a: &Big, b: &Big| { let mut r = *a; for i in 0..32 { r[i] = r[i].wrapping_add(b[i]); } r };
        let v: Vec<Big> = (0..500_000u64).map(|i| [i % 7; 32]).collect();
        let seq = median_time(reps, || v.iter().scan([0u64; 32], |s, x| { *s = add_big(s, x); Some(*s) }).collect::<Vec<_>>());
        let par = median_time(reps, || v.par_iter().copied().scan(add_big, [0u64; 32]).collect::<Vec<_>>());
        row("[u64;32] add n=500k", Some(seq), par);
        // 2. heap T: per-element allocation and drop
        let v: Vec<Box<u64>> = (0..2_000_000u64).map(|i| Box::new(i % 7)).collect();
        let seq = median_time(reps, || v.iter().scan(Box::new(0u64), |s, x| { *s = Box::new(**s + **x); Some(s.clone()) }).collect::<Vec<_>>());
        let par = median_time(reps, || v.par_iter().cloned().scan(|a, b| Box::new(**a + **b), Box::new(0u64)).collect::<Vec<_>>());
        row("Box<u64> add n=2M", Some(seq), par);
        // 3. unindexed input
        let v: Vec<u64> = (0..10_000_000u64).map(|i| i % 7).collect();
        let par = median_time(reps, || v.par_iter().copied().filter(|_| true).scan(|a, b| a + b, 0).collect::<Vec<_>>());
        row("u64 add n=10M, filter (unindexed)", None, par);
        // 4. short-circuit consumer (phase 1 is eager; phase 2 can stop early)
        let par = median_time(reps, || v.par_iter().copied().scan(|a, b| a + b, 0).find_first(|&x| x > 1000));
        row("u64 add n=10M, find_first early", None, par);
        let par = median_time(reps, || v.par_iter().copied().scan(|a, b| a + b, 0).sum::<u64>());
        row("u64 add n=10M, sum (no collect)", None, par);
        // 5. per-thread-count sensitive set
        let d = 64;
        let m: Vec<Array2<f64>> = (0..2000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        let par = median_time(9, || m.par_iter().cloned().filter(|_| true).scan(|a, b| a.dot(b), Array2::eye(d)).collect::<Vec<_>>());
        row("64x64 matmul n=2k, filter (unindexed)", None, par);
        let par = median_time(9, || m.par_iter().cloned().scan(|a, b| a.dot(b), Array2::eye(d)).collect::<Vec<_>>());
        row("64x64 matmul n=2k", None, par);
        let v2: Vec<M2> = (0..1_000_000).map(|i| { let x = (i % 13) as f64 * 1e-3; [1.0, x, -x, 1.0] }).collect();
        let par = median_time(reps, || v2.par_iter().copied().scan(m2mul, [1.0, 0.0, 0.0, 1.0]).collect::<Vec<_>>());
        row("2x2 matmul n=1M", None, par);
        let par = median_time(reps, || v.par_iter().copied().scan(|a, b| a + b, 0).collect::<Vec<_>>());
        row("u64 add n=10M", None, par);
        return;
    }
    if which == "big64" {
        let d = 64;
        let v: Vec<Array2<f64>> = (0..2000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        for &ml in &[2000 / 56, 2000 / 14] {
            let mut tb = Vec::new(); let mut tc = Vec::new();
            for _ in 0..41 {
                let t0 = Instant::now();
                let sc = v.par_iter().cloned().with_min_len(ml).scan(|a, b| a.dot(b), Array2::eye(d));
                let t1 = Instant::now();
                black_box(sc.collect::<Vec<_>>());
                tb.push((t1 - t0).as_secs_f64()); tc.push(t1.elapsed().as_secs_f64());
            }
            tb.sort_by(|a, b| a.partial_cmp(b).unwrap()); tc.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("64x64 n=2000 min_len={ml:<4} p1+offsets={} p2+collect={}", ms(tb[20]), ms(tc[20]));
        }
        return;
    }
    if which == "small" {
        for &n in &[30_000usize, 100_000, 300_000] {
            let v: Vec<u64> = (0..n as u64).map(|i| i % 7).collect();
            for &ml in &[1usize, n / 64] {
                let mut tb = Vec::new(); let mut tc = Vec::new();
                for _ in 0..401 {
                    let t0 = Instant::now();
                    let sc = v.par_iter().copied().with_min_len(ml).scan(|a, b| a + b, 0);
                    let t1 = Instant::now();
                    black_box(sc.collect::<Vec<_>>());
                    tb.push((t1 - t0).as_secs_f64()); tc.push(t1.elapsed().as_secs_f64());
                }
                tb.sort_by(|a, b| a.partial_cmp(b).unwrap()); tc.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("n={n:<7} min_len={ml:<5} p1+offsets={} p2+collect={}", ms(tb[200]), ms(tc[200]));
            }
        }
        return;
    }
    if which == "prof-p1" {
        let v: Vec<u64> = (0..10_000_000u64).map(|i| i % 7).collect();
        for _ in 0..300 { black_box(v.par_iter().copied().with_min_len(10_000_000 / 56).scan(|a, b| a + b, 0).collect::<Vec<_>>()); }
        return;
    }
    if which == "prof-add" {
        let v: Vec<u64> = (0..50_000_000u64).map(|i| i % 7).collect();
        for _ in 0..40 { black_box(v.par_iter().copied().scan(|a, b| a + b, 0).collect::<Vec<_>>()); }
        return;
    }
    if which == "prof-big" {
        let d = 64;
        let v: Vec<Array2<f64>> = (0..2000).map(|_| Array2::from_shape_fn((d, d), |(i, j)| ((i * d + j) % 5) as f64 * 0.01)).collect();
        for _ in 0..20 { black_box(v.par_iter().cloned().scan(|a, b| a.dot(b), Array2::eye(d)).collect::<Vec<_>>()); }
        return;
    }
    if which == "check" {
        for len in (0..300).chain([1000, 4097, 100_000, 1_000_003]) {
            let v: Vec<u64> = (0..len as u64).map(|i| i * 3 % 11).collect();
            let want: Vec<u64> = v.iter().scan(0u64, |s, x| { *s += x; Some(*s) }).collect();
            for &ml in &[1usize, 3, 64, 1 << 30] {
                for &po in &[false, true] {
                    let it = || v2::scan(v.par_iter().copied().with_min_len(ml), |a: &u64, b: &u64| a + b, 0, po);
                    assert_eq!(it().collect::<Vec<_>>(), want, "collect len={len} ml={ml}");
                    // exercise the IntoIter path (sequential iterators, both ends)
                    let z: Vec<u64> = it().zip(0..len).map(|(a, _)| a).collect();
                    assert_eq!(z, want, "zip len={len}");
                    let mut r: Vec<u64> = it().rev().collect();
                    r.reverse();
                    assert_eq!(r, want, "rev len={len}");
                    assert_eq!(it().with_max_len(7).collect::<Vec<_>>(), want, "maxlen7 len={len}");
                    // unindexed input
                    let f: Vec<u64> = v2::scan(v.par_iter().copied().filter(|_| true), |a: &u64, b: &u64| a + b, 0, po).collect();
                    assert_eq!(f, want);
                }
            }
        }
        println!("v2 correctness OK");
        return;
    }
    if which == "all" || which == "add" {
        for &n in &[100_000, 1_000_000, 10_000_000, 50_000_000] { add_suite(n, if n > 10_000_000 { 5 } else { 21 }); }
    }
    if which == "all" || which == "m2" {
        for &n in &[1_000_000, 10_000_000] { m2_suite(n, 11); }
    }
    if which == "all" || which == "big" {
        bigmat_suite(20_000, 16, 5);
        bigmat_suite(2_000, 64, 5);
    }
}
