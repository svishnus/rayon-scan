//! Prototype v2 of rayon-scan's algorithm.
//!
//! Changes vs. orig:
//!  1. Phase-1 folder overrides `consume_iter`: reserves from size_hint and keeps the
//!     running accumulator in a local instead of re-reading `vec.last()` through a
//!     by-value `Self` on every element.
//!  2. Phase-1 reduction builds a tree whose nodes carry the subtree total (up-sweep,
//!     parallel for free inside rayon's join tree). Offsets are then computed with a
//!     parallel down-sweep (O(log k) depth) instead of an O(k) sequential loop.
//!  3. Phase 2 is an `IndexedParallelIterator`: exact length is known, splits can land
//!     anywhere (not just at chunk boundaries), and `collect()` writes straight into
//!     the destination Vec in parallel instead of LinkedList<Vec> + sequential append.
//!  4. Phase-2 fold is a nested loop per chunk (no `flat_map`).
use rayon::iter::plumbing::*;
use rayon::prelude::*;

pub fn scan<PI, P, T>(pi: PI, op: P, id: T, par_offsets: bool) -> Scan<T, P>
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send + Sync,
{
    let tree = pi.drive_unindexed(P1Consumer { op: &op });
    let (chunks, offsets) = flatten(tree, &op, id, par_offsets);
    Scan::new(chunks, offsets, op)
}

/// Instrumented: (output, [phase1, offsets, phase2+collect] secs, chunk count)
pub fn scan_timed<PI, P, T>(pi: PI, op: P, id: T, par_offsets: bool) -> (Vec<T>, [f64; 4], usize)
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send + Sync,
{
    use std::time::Instant;
    let t0 = Instant::now();
    let tree = pi.drive_unindexed(P1Consumer { op: &op });
    let t1 = Instant::now();
    let (chunks, offsets) = flatten(tree, &op, id, par_offsets);
    let t2 = Instant::now();
    let k = chunks.len();
    let out: Vec<T> = Scan::new(chunks, offsets, op).collect();
    let t3 = Instant::now();
    let d = |a: Instant, b: Instant| (b - a).as_secs_f64();
    (out, [d(t0, t1), 0.0, d(t1, t2), d(t2, t3)], k)
}

/******** phase 1: per-leaf sequential scan + up-sweep of totals ********/

pub enum Tree<T> {
    Empty,
    Leaf(Vec<T>),
    Node { l: Box<Tree<T>>, r: Box<Tree<T>>, total: T, leaves: usize },
}

impl<T> Tree<T> {
    fn total(&self) -> &T {
        match self {
            Tree::Leaf(v) => v.last().unwrap(),
            Tree::Node { total, .. } => total,
            Tree::Empty => unreachable!(),
        }
    }
    fn leaves(&self) -> usize {
        match self {
            Tree::Empty => 0,
            Tree::Leaf(_) => 1,
            Tree::Node { leaves, .. } => *leaves,
        }
    }
}

struct P1Consumer<'p, P> {
    op: &'p P,
}

impl<'p, T, P> Consumer<T> for P1Consumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Folder = P1Folder<'p, T, P>;
    type Reducer = P1Reducer<'p, P>;
    type Result = Tree<T>;
    fn split_at(self, _i: usize) -> (Self, Self, Self::Reducer) {
        (P1Consumer { op: self.op }, P1Consumer { op: self.op }, P1Reducer { op: self.op })
    }
    fn into_folder(self) -> Self::Folder {
        P1Folder { vec: Vec::new(), op: self.op }
    }
    fn full(&self) -> bool {
        false
    }
}

impl<'p, T, P> UnindexedConsumer<T> for P1Consumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn split_off_left(&self) -> Self {
        P1Consumer { op: self.op }
    }
    fn to_reducer(&self) -> Self::Reducer {
        P1Reducer { op: self.op }
    }
}

struct P1Folder<'p, T, P> {
    vec: Vec<T>,
    op: &'p P,
}

impl<'p, T, P> Folder<T> for P1Folder<'p, T, P>
where
    P: Fn(&T, &T) -> T,
{
    type Result = Tree<T>;

    fn consume(mut self, item: T) -> Self {
        let next = match self.vec.last() {
            None => item,
            Some(prev) => (self.op)(prev, &item),
        };
        self.vec.push(next);
        self
    }

    fn consume_iter<I: IntoIterator<Item = T>>(mut self, iter: I) -> Self {
        let mut iter = iter.into_iter();
        self.vec.reserve(iter.size_hint().0);
        let mut acc = match self.vec.pop() {
            Some(last) => last,
            None => match iter.next() {
                Some(first) => first,
                None => return self,
            },
        };
        for item in iter {
            let next = (self.op)(&acc, &item);
            self.vec.push(std::mem::replace(&mut acc, next));
        }
        self.vec.push(acc);
        self
    }

    fn complete(self) -> Tree<T> {
        if self.vec.is_empty() { Tree::Empty } else { Tree::Leaf(self.vec) }
    }
    fn full(&self) -> bool {
        false
    }
}

struct P1Reducer<'p, P> {
    op: &'p P,
}

impl<'p, T, P> Reducer<Tree<T>> for P1Reducer<'p, P>
where
    P: Fn(&T, &T) -> T,
{
    fn reduce(self, l: Tree<T>, r: Tree<T>) -> Tree<T> {
        match (l, r) {
            (Tree::Empty, x) | (x, Tree::Empty) => x,
            (l, r) => {
                let total = (self.op)(l.total(), r.total());
                let leaves = l.leaves() + r.leaves();
                Tree::Node { l: Box::new(l), r: Box::new(r), total, leaves }
            }
        }
    }
}

/******** offsets: parallel down-sweep ********/

fn flatten<T, P>(tree: Tree<T>, op: &P, id: T, par: bool) -> (Vec<Vec<T>>, Vec<T>)
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Sync,
{
    let k = tree.leaves();
    let mut offs: Vec<Option<T>> = (0..k).map(|_| None).collect();
    if par {
        if k > 0 {
            down(&tree, &id, &mut offs, op);
        }
    } else {
        // Sequential baseline (same as orig's compute_offsets).
        let mut leaves = Vec::with_capacity(k);
        collect_leaf_refs(&tree, &mut leaves);
        let mut prev: Option<&T> = None;
        for i in 1..k {
            let a = prev.unwrap_or(&id);
            offs[i] = Some(op(a, leaves[i - 1].last().unwrap()));
            prev = offs[i].as_ref();
        }
    }
    if k > 0 {
        offs[0] = Some(id);
    }
    let mut chunks = Vec::with_capacity(k);
    into_leaves(tree, &mut chunks);
    (chunks, offs.into_iter().map(Option::unwrap).collect())
}

/// Fills offsets for every leaf of `node` except its first (which the caller owns).
fn down<T, P>(node: &Tree<T>, off: &T, out: &mut [Option<T>], op: &P)
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Sync,
{
    if let Tree::Node { l, r, .. } = node {
        let new_off = op(off, l.total());
        let (ol, or) = out.split_at_mut(l.leaves());
        rayon::join(|| down(l, off, ol, op), || down(r, &new_off, or, op));
        or[0] = Some(new_off);
    }
}

fn collect_leaf_refs<'a, T>(t: &'a Tree<T>, out: &mut Vec<&'a Vec<T>>) {
    match t {
        Tree::Empty => {}
        Tree::Leaf(v) => out.push(v),
        Tree::Node { l, r, .. } => {
            collect_leaf_refs(l, out);
            collect_leaf_refs(r, out);
        }
    }
}

fn into_leaves<T>(t: Tree<T>, out: &mut Vec<Vec<T>>) {
    match t {
        Tree::Empty => {}
        Tree::Leaf(v) => out.push(v),
        Tree::Node { l, r, .. } => {
            into_leaves(*l, out);
            into_leaves(*r, out);
        }
    }
}

/******** phase 2: indexed producer over the flattened index space ********/

pub struct Scan<T, P> {
    chunks: Vec<Vec<T>>,
    offsets: Vec<T>,
    starts: Vec<usize>, // starts[i] = global index of chunks[i][0]; starts[k] = len
    op: P,
}

impl<T, P> Scan<T, P> {
    fn new(chunks: Vec<Vec<T>>, offsets: Vec<T>, op: P) -> Self {
        let mut starts = Vec::with_capacity(chunks.len() + 1);
        let mut s = 0;
        starts.push(0);
        for c in &chunks {
            s += c.len();
            starts.push(s);
        }
        Scan { chunks, offsets, starts, op }
    }
}

impl<T, P> ParallelIterator for Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;
    fn drive_unindexed<C: UnindexedConsumer<T>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }
    fn opt_len(&self) -> Option<usize> {
        Some(*self.starts.last().unwrap())
    }
}

impl<T, P> IndexedParallelIterator for Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn len(&self) -> usize {
        *self.starts.last().unwrap()
    }
    fn drive<C: Consumer<T>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }
    fn with_producer<CB: ProducerCallback<T>>(self, callback: CB) -> CB::Output {
        let len = self.len();
        callback.callback(P2Producer {
            chunks: &self.chunks,
            offsets: &self.offsets,
            starts: &self.starts,
            lo: 0,
            hi: len,
            op: &self.op,
        })
    }
}

struct P2Producer<'a, T, P> {
    chunks: &'a [Vec<T>],
    offsets: &'a [T],
    starts: &'a [usize],
    lo: usize,
    hi: usize,
    op: &'a P,
}

impl<'a, T, P> P2Producer<'a, T, P> {
    fn chunk_of(&self, g: usize) -> usize {
        self.starts.partition_point(|&s| s <= g) - 1
    }
}

impl<'a, T, P> Producer for P2Producer<'a, T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;
    type IntoIter = P2Iter<'a, T, P>;

    fn into_iter(self) -> Self::IntoIter {
        let (fc, bc) = if self.lo < self.hi {
            (self.chunk_of(self.lo), self.chunk_of(self.hi - 1))
        } else {
            (0, 0)
        };
        P2Iter { p: self, fc, bc }
    }

    fn split_at(self, mid: usize) -> (Self, Self) {
        let m = self.lo + mid;
        (
            P2Producer { hi: m, ..self },
            P2Producer { lo: m, ..self },
        )
    }

    fn fold_with<F: Folder<T>>(self, mut folder: F) -> F {
        if self.lo >= self.hi {
            return folder;
        }
        let mut c = self.chunk_of(self.lo);
        let mut g = self.lo;
        while g < self.hi && !folder.full() {
            let s = self.starts[c];
            let e = self.starts[c + 1].min(self.hi);
            let off = &self.offsets[c];
            let op = self.op;
            folder = folder.consume_iter(self.chunks[c][g - s..e - s].iter().map(|x| op(off, x)));
            g = e;
            c += 1;
        }
        folder
    }
}

impl<'a, T, P> Clone for P2Producer<'a, T, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, T, P> Copy for P2Producer<'a, T, P> {}

struct P2Iter<'a, T, P> {
    p: P2Producer<'a, T, P>,
    fc: usize,
    bc: usize,
}

impl<'a, T, P: Fn(&T, &T) -> T> Iterator for P2Iter<'a, T, P> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.p.lo >= self.p.hi {
            return None;
        }
        while self.p.lo >= self.p.starts[self.fc + 1] {
            self.fc += 1;
        }
        let g = self.p.lo;
        self.p.lo += 1;
        let x = &self.p.chunks[self.fc][g - self.p.starts[self.fc]];
        Some((self.p.op)(&self.p.offsets[self.fc], x))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.p.hi - self.p.lo;
        (n, Some(n))
    }
}

impl<'a, T, P: Fn(&T, &T) -> T> DoubleEndedIterator for P2Iter<'a, T, P> {
    fn next_back(&mut self) -> Option<T> {
        if self.p.lo >= self.p.hi {
            return None;
        }
        self.p.hi -= 1;
        let g = self.p.hi;
        while g < self.p.starts[self.bc] {
            self.bc -= 1;
        }
        let x = &self.p.chunks[self.bc][g - self.p.starts[self.bc]];
        Some((self.p.op)(&self.p.offsets[self.bc], x))
    }
}

impl<'a, T, P: Fn(&T, &T) -> T> ExactSizeIterator for P2Iter<'a, T, P> {}

/******** experiment: in-place slice scan (no intermediate buffers) ********/
pub fn par_scan_inplace<T, P>(xs: &mut [T], op: P, chunks_per_thread: usize)
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Sync,
{
    let n = xs.len();
    if n == 0 { return; }
    let k = (rayon::current_num_threads() * chunks_per_thread).max(1);
    let cs = n.div_ceil(k).max(1);
    // Phase 1: local in-place scan of each chunk.
    xs.par_chunks_mut(cs).for_each(|c| {
        for i in 1..c.len() {
            let (a, b) = c.split_at_mut(i);
            b[0] = op(&a[i - 1], &b[0]);
        }
    });
    if n <= cs { return; }
    // Chunk 0 is already final; its last element is chunk 1's offset (borrowed).
    let (first, rest) = xs.split_at_mut(cs);
    let first_tot: &T = &first[cs - 1];
    // offs[j] = offset for rest-chunk j+1 (j >= 0), i.e. prefix through rest-chunk j.
    let nrest = rest.len().div_ceil(cs);
    let mut offs: Vec<T> = Vec::with_capacity(nrest.saturating_sub(1));
    for j in 0..nrest.saturating_sub(1) {
        let prev = if j == 0 { first_tot } else { &offs[j - 1] };
        let o = op(prev, &rest[(j + 1) * cs - 1]);
        offs.push(o);
    }
    // Phase 2: add offsets in place (chunk 0 needs no work at all).
    rest.par_chunks_mut(cs).enumerate().for_each(|(j, c)| {
        let o = if j == 0 { first_tot } else { &offs[j - 1] };
        for x in c.iter_mut() { *x = op(o, x); }
    });
}
