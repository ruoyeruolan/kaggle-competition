//! Forward closure + meet-in-the-middle solver for Santa 2026 "The Elf Calculator".
//!
//! Input (stdin, whitespace separated lines):
//!   line 1: value_limit
//!   line 2: starting values
//!   line 3: targets
//!   line 4 (optional): parameters "key=value ..."
//! Output (stdout): one instruction per line: "op i j d".

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::cell::Cell;
use std::time::Instant;

thread_local! {
    static PROF: [Cell<f64>; 8] = Default::default();
}

/// Add elapsed seconds since `t0` to profile slot `k` (printed when FM_PROF is set).
fn prof(k: usize, t0: Instant) {
    PROF.with(|p| p[k].set(p[k].get() + t0.elapsed().as_secs_f64()));
}

const NREG: usize = 48;
const MAP_BITS: u32 = 20;
/// Closure size cap: keeps the open-addressing table at most ~70% full (bounded memory).
const MAX_NODES: usize = (1usize << MAP_BITS) * 7 / 10;
const FILTER_BITS: u32 = 24;

#[derive(Clone, Copy, Default)]
struct Node {
    v: u64,
    a: u64,
    b: u64,
    par: u64, // the level-1 ancestor of a level-2 node (0 if none)
    op: u8,
    lvl: u8,
}

/// Open-addressing hash map u64 -> u32 (key 0 = empty) with cheap clearing.
struct Map {
    keys: Vec<u64>,
    vals: Vec<u32>,
    used: Vec<u32>,
    mask: usize,
    shift: u32,
    filter: Vec<u64>,
    fshift: u32,
}

impl Map {
    fn new(bits: u32, fbits: u32) -> Self {
        let n = 1usize << bits;
        Map {
            keys: vec![0; n],
            vals: vec![0; n],
            used: Vec::new(),
            mask: n - 1,
            shift: 64 - bits,
            filter: vec![0; (1usize << fbits) / 64],
            fshift: 64 - fbits,
        }
    }
    #[inline]
    fn h(&self, k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }
    #[inline]
    fn fh(&self, k: u64) -> usize {
        (k.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> self.fshift) as usize
    }
    fn clear(&mut self) {
        for &i in &self.used {
            self.keys[i as usize] = 0;
        }
        self.used.clear();
        for x in self.filter.iter_mut() {
            *x = 0;
        }
    }
    #[inline]
    fn maybe(&self, k: u64) -> bool {
        let f = self.fh(k);
        (self.filter[f >> 6] >> (f & 63)) & 1 == 1
    }
    #[inline]
    fn get(&self, k: u64) -> Option<u32> {
        if !self.maybe(k) {
            return None;
        }
        let mut i = self.h(k);
        loop {
            let kk = self.keys[i];
            if kk == k {
                return Some(self.vals[i]);
            }
            if kk == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline]
    fn insert(&mut self, k: u64, v: u32) -> bool {
        let mut i = self.h(k);
        loop {
            let kk = self.keys[i];
            if kk == k {
                return false;
            }
            if kk == 0 {
                self.keys[i] = k;
                self.vals[i] = v;
                self.used.push(i as u32);
                let f = self.fh(k);
                self.filter[f >> 6] |= 1u64 << (f & 63);
                return true;
            }
            i = (i + 1) & self.mask;
        }
    }
}

#[inline]
fn apply(op: u8, a: u64, b: u64) -> Option<u64> {
    match op {
        b'+' => a.checked_add(b),
        b'-' => {
            if a > b {
                Some(a - b)
            } else {
                None
            }
        }
        b'*' => a.checked_mul(b),
        b'/' => {
            if b != 0 && a % b == 0 {
                Some(a / b)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Inverses of t with respect to operand y: (u, op, y_is_left).
/// y_is_left = false means t = u op y; true means t = y op u.
#[inline]
fn inverses(t: u64, y: u64, limit: u64, out: &mut [(u64, u8, bool); 6]) -> usize {
    let mut n = 0;
    if t > y {
        out[n] = (t - y, b'+', false);
        n += 1;
    }
    if let Some(u) = t.checked_add(y) {
        if u <= limit {
            out[n] = (u, b'-', false);
            n += 1;
        }
    }
    if y > t {
        out[n] = (y - t, b'-', true);
        n += 1;
        if y % t == 0 {
            out[n] = (y / t, b'/', true);
            n += 1;
        }
    }
    if y > 1 {
        if t % y == 0 {
            out[n] = (t / y, b'*', false);
            n += 1;
        }
        if let Some(u) = t.checked_mul(y) {
            if u <= limit {
                out[n] = (u, b'/', false);
                n += 1;
            }
        }
    }
    n
}

type Deriv = Vec<(u64, u8, u64, u64)>; // (value, op, a, b) in topological order

/// A plan to produce t: map values it references plus extra nodes on top.
#[derive(Clone, Debug)]
struct Plan {
    cost: u32,
    refs: Vec<u64>,
    extras: Deriv,
}

enum Choice {
    Exact(Plan),
    Fb(u64, u64, u64, bool),
    Near(u64, u8, u64, u64),
}

struct Snapshot {
    regs: [u64; NREG],
    last: [u64; NREG],
    clock: u64,
    prog_len: usize,
    tail: Vec<(u8, usize, usize, usize)>,
    remaining: HashSet<u64>,
    pins: Vec<u64>,
}

struct Clo {
    limit: u64,
    nodes: Vec<Node>,
    map: Map,
    n_s: usize,
    l1_end: usize,
    sorted: Vec<u64>,
    /// new-node ids (clos) of sorted[k]
    sclos: Vec<[u64; 2]>,
    osorted: Vec<u64>,
    sorted_ok: bool,
    /// live set the closure was built from (rebuild is skipped when unchanged)
    sig: Vec<u64>,
}

impl Clo {
    fn new(limit: u64) -> Self {
        Clo {
            limit,
            nodes: Vec::with_capacity(1 << 21),
            map: Map::new(MAP_BITS, FILTER_BITS),
            n_s: 0,
            l1_end: 0,
            sorted: Vec::new(),
            sclos: Vec::new(),
            osorted: Vec::new(),
            sorted_ok: false,
            sig: Vec::new(),
        }
    }

    #[inline]
    fn add(&mut self, v: u64, op: u8, a: u64, b: u64, lvl: u8, par: u64) {
        if v == 0 || v > self.limit || self.nodes.len() >= MAX_NODES {
            return;
        }
        let idx = self.nodes.len() as u32;
        if self.map.insert(v, idx) {
            self.nodes.push(Node { v, a, b, par, op, lvl });
        }
    }

    fn build(&mut self, s: &[u64], level2: bool) {
        if level2 && self.sig.as_slice() == s {
            return;
        }
        self.sig.clear();
        self.sig.extend_from_slice(s);
        if !level2 {
            self.sig.clear();
        }
        PROF.with(|p| p[5].set(p[5].get() + 1.0));
        self.map.clear();
        self.nodes.clear();
        self.sorted_ok = false;
        for &v in s {
            self.add(v, 0, 0, 0, 0, 0);
        }
        self.n_s = self.nodes.len();
        let n = self.n_s;
        for i in 0..n {
            for j in i..n {
                let a = self.nodes[i].v;
                let b = self.nodes[j].v;
                if let Some(x) = a.checked_add(b) {
                    self.add(x, b'+', a, b, 1, 0);
                }
                if let Some(x) = a.checked_mul(b) {
                    self.add(x, b'*', a, b, 1, 0);
                }
                if a != b {
                    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
                    self.add(hi - lo, b'-', hi, lo, 1, 0);
                    if hi % lo == 0 {
                        self.add(hi / lo, b'/', hi, lo, 1, 0);
                    }
                } else {
                    self.add(1, b'/', a, a, 1, 0);
                }
            }
        }
        self.l1_end = self.nodes.len();
        if !level2 {
            return;
        }
        let lim = self.limit;
        for x in n..self.l1_end {
            let xv = self.nodes[x].v;
            if let Some(y) = xv.checked_add(xv) {
                self.add(y, b'+', xv, xv, 2, xv);
            }
            if let Some(y) = xv.checked_mul(xv) {
                self.add(y, b'*', xv, xv, 2, xv);
            }
            for j in 0..n {
                let sv = self.nodes[j].v;
                let sum = xv + sv; // both <= limit < 2^63
                if sum <= lim {
                    self.add(sum, b'+', xv, sv, 2, xv);
                }
                if let Some(p) = xv.checked_mul(sv) {
                    if p <= lim {
                        self.add(p, b'*', xv, sv, 2, xv);
                    }
                }
                if xv > sv {
                    self.add(xv - sv, b'-', xv, sv, 2, xv);
                    if xv % sv == 0 {
                        self.add(xv / sv, b'/', xv, sv, 2, xv);
                    }
                } else if sv > xv {
                    self.add(sv - xv, b'-', sv, xv, 2, xv);
                    if sv % xv == 0 {
                        self.add(sv / xv, b'/', sv, xv, 2, xv);
                    }
                }
            }
        }
    }

    fn ensure_sorted(&mut self) {
        if !self.sorted_ok {
            let t0 = Instant::now();
            let mut tmp: Vec<(u64, [u64; 2])> = self.nodes.iter().map(|n| (n.v, self.clos(n))).collect();
            tmp.sort_unstable_by_key(|x| x.0);
            self.sorted.clear();
            self.sorted.extend(tmp.iter().map(|x| x.0));
            self.sclos.clear();
            self.sclos.extend(tmp.iter().map(|x| x.1));
            self.osorted.clear();
            self.osorted.extend(self.nodes[..self.l1_end].iter().map(|n| n.v));
            self.osorted.sort_unstable();
            self.sorted_ok = true;
            prof(6, t0);
        }
    }

    #[inline]
    fn node(&self, v: u64) -> Option<&Node> {
        self.map.get(v).map(|i| &self.nodes[i as usize])
    }

    /// New (non-S) nodes needed to have v: up to 2 values.
    #[inline]
    fn clos(&self, n: &Node) -> [u64; 2] {
        match n.lvl {
            0 => [0, 0],
            1 => [n.v, 0],
            _ => [n.v, n.par],
        }
    }

    /// Expand v (a map value) into derivation steps, appending to out, deduplicated.
    fn expand(&self, v: u64, out: &mut Deriv, seen: &mut Vec<u64>) {
        let n = match self.node(v) {
            Some(n) => *n,
            None => return,
        };
        if n.lvl == 0 || seen.contains(&v) {
            return;
        }
        self.expand(n.a, out, seen);
        self.expand(n.b, out, seen);
        seen.push(v);
        out.push((v, n.op, n.a, n.b));
    }

    fn materialize(&self, p: &Plan) -> Deriv {
        let mut out = Vec::new();
        let mut seen = Vec::new();
        for &r in &p.refs {
            self.expand(r, &mut out, &mut seen);
        }
        for &e in &p.extras {
            if !seen.contains(&e.0) {
                seen.push(e.0);
                out.push(e);
            }
        }
        out
    }
}

#[inline]
fn union_count(xs: &[u64]) -> u32 {
    let mut c = 0u32;
    for i in 0..xs.len() {
        let x = xs[i];
        if x == 0 {
            continue;
        }
        if xs[..i].contains(&x) {
            continue;
        }
        c += 1;
    }
    c
}

struct Params {
    fast_th: u32,
    deep: bool,
    unk_base: f64,
    unk_rate: f64,
    unk_free_bits: f64,
    topk: usize,
    order: u32,
    rshift: u32,
    near: usize,
    exact_bias: f64,
    prefer_near: bool,
    cal: bool,
    look_k: usize,
    look_depth: u32,
    look_mix: bool,
    seed: u64,
    evict: u32,
    evict_w: u64,
    window: bool,
    tie_w: f64,
    evict_u: u64,
    debug: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { fast_th: 3, deep: true, unk_base: 3.0, unk_rate: 6.0, unk_free_bits: 14.0, topk: 24, order: 0, rshift: 6, near: 8, exact_bias: 0.5, prefer_near: true, cal: std::env::var("FM_CAL").is_ok(), look_k: 4, look_depth: 1, look_mix: false, seed: 1, evict: 4, evict_w: 10, window: false, tie_w: 0.9, evict_u: 0, debug: std::env::var("FM_DEBUG").is_ok() }
    }
}

struct Solver {
    limit: u64,
    regs: [u64; NREG],
    last: [u64; NREG],
    clock: u64,
    start: Vec<u64>,
    pins: Vec<u64>,
    targets: Vec<u64>,
    prog: Vec<(u8, usize, usize, usize)>,
    remaining: HashSet<u64>,
    clo: Clo,
    p: Params,
    rng: u64,
}

impl Solver {
    fn is_target(&self, v: u64) -> bool {
        self.targets.binary_search(&v).is_ok()
    }

    fn find(&self, v: u64) -> Option<usize> {
        self.regs.iter().position(|&x| x == v)
    }

    fn live(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.regs.iter().cloned().filter(|&x| x != 0).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn emit(&mut self, op: u8, a: u64, b: u64, v: u64, protect: &[u64]) {
        if self.find(v).is_some() {
            return;
        }
        let i = self.find(a).expect("operand a not live");
        let j = self.find(b).expect("operand b not live");
        let got = apply(op, a, b).expect("bad op");
        assert!(got == v && v <= self.limit && v > 0, "value mismatch");
        self.clock += 1;
        // a read refreshes recency plus a bonus, so operands that get reused stay in the pool
        self.last[i] = self.last[i].max(self.clock + self.p.evict_u);
        self.last[j] = self.last[j].max(self.clock + self.p.evict_u);
        let d = if let Some(d) = self.regs.iter().position(|&x| x == 0) {
            d
        } else {
            let mut best: Option<(u64, usize)> = None;
            for pass in 0..3 {
                for r in 0..NREG {
                    let x = self.regs[r];
                    if protect.contains(&x) || self.pins.contains(&x) {
                        continue;
                    }
                    if pass < 2 && self.start.contains(&x) {
                        continue;
                    }
                    if pass == 0 && self.p.evict == 2 && self.is_target(x) {
                        continue;
                    }
                    if pass == 0 && self.p.evict != 0 && self.p.evict != 2 && !self.is_target(x) {
                        continue;
                    }
                    // key: smaller = evict first. evict>=3 mixes in magnitude (big values go first).
                    let key = match self.p.evict {
                        3 => u64::MAX - x,
                        4 => (self.last[r] + 1_000_000).saturating_sub(((64 - x.leading_zeros()) as u64) * self.p.evict_w),
                        _ => self.last[r],
                    };
                    if best.map_or(true, |(l, _)| key < l) {
                        best = Some((key, r));
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            best.expect("no register available").1
        };
        self.regs[d] = v;
        self.clock += 1;
        self.last[d] = self.clock;
        self.prog.push((op, i, j, d));
        self.remaining.remove(&v);
    }

    fn commit(&mut self, d: &Deriv) {
        let mut protect: Vec<u64> = Vec::with_capacity(d.len() * 3);
        for &(v, _, a, b) in d {
            protect.push(v);
            protect.push(a);
            protect.push(b);
        }
        for &(v, op, a, b) in d {
            self.emit(op, a, b, v, &protect);
        }
    }

    /// Fast search: t from S/L1/L2 lookups; t = y op u with y in S∪L1, u in map.
    fn fast(&self, t: u64) -> Option<Plan> {
        let c = &self.clo;
        if let Some(n) = c.node(t) {
            return Some(Plan { cost: n.lvl as u32, refs: vec![t], extras: vec![] });
        }
        let mut best: Option<(u32, u64, u8, bool, u64)> = None;
        let mut inv = [(0u64, 0u8, false); 6];
        for yi in 0..c.l1_end {
            let y = c.nodes[yi];
            let cy = c.clos(&y);
            let k = inverses(t, y.v, c.limit, &mut inv);
            for &(u, op, yl) in &inv[..k] {
                if let Some(un) = c.node(u) {
                    let cu = c.clos(un);
                    let cost = union_count(&[cy[0], cy[1], cu[0], cu[1]]) + 1;
                    if best.map_or(true, |b| cost < b.0) {
                        best = Some((cost, y.v, op, yl, u));
                    }
                }
            }
        }
        best.map(|(cost, y, op, yl, u)| {
            let (a, b) = if yl { (y, u) } else { (u, y) };
            Plan { cost, refs: vec![a, b], extras: vec![(t, op, a, b)] }
        })
    }

    /// Windowed product scan: t = m*y ± r with m in L<=2, y in S∪L1, |r| <= t >> rshift, r in map.
    fn window_scan(&mut self, t: u64, rshift: u32, best_cost: u32) -> Option<Plan> {
        self.clo.ensure_sorted();
        let c = &self.clo;
        let o = &c.osorted;
        let rr = (t >> rshift).max(1);
        let lo_t = t.saturating_sub(rr);
        let hi_t = t.saturating_add(rr).min(c.limit);
        let mut best: Option<(u32, u64, u64, u64)> = None;
        let mut bc = best_cost;
        // m ascending => window over y descending; use two moving pointers (indices into o).
        let mut hi_ix = o.len(); // exclusive upper bound
        let mut lo_ix = o.len();
        for &m in c.sorted.iter() {
            if m < 2 {
                continue;
            }
            if m > hi_t {
                break;
            }
            let ylo = (lo_t + m - 1) / m; // ceil
            let yhi = hi_t / m;
            if yhi < 2 {
                break;
            }
            while hi_ix > 0 && o[hi_ix - 1] > yhi {
                hi_ix -= 1;
            }
            while lo_ix > 0 && o[lo_ix - 1] >= ylo {
                lo_ix -= 1;
            }
            if lo_ix >= hi_ix {
                continue;
            }
            let nm = c.node(m).unwrap();
            let cm = c.clos(nm);
            for &y in &o[lo_ix..hi_ix] {
                if y < m {
                    // each unordered pair once when both are in o; keep pairs where y >= m or m not in o
                    if nm.lvl <= 1 {
                        continue;
                    }
                }
                let p = m * y;
                let (r, _minus) = if p >= t { (p - t, true) } else { (t - p, false) };
                let ny = c.node(y).unwrap();
                let cy = c.clos(ny);
                if r == 0 {
                    let cost = union_count(&[cm[0], cm[1], cy[0], cy[1]]) + 1;
                    if cost < bc {
                        bc = cost;
                        best = Some((cost, m, y, 0));
                    }
                    continue;
                }
                if let Some(nr) = c.node(r) {
                    let cr = c.clos(nr);
                    let cost = union_count(&[cm[0], cm[1], cy[0], cy[1], cr[0], cr[1]]) + 2;
                    if cost < bc {
                        bc = cost;
                        best = Some((cost, m, y, r));
                    }
                }
            }
        }
        best.map(|(cost, m, y, r)| {
            let p = m * y;
            let mut extras: Deriv = vec![(p, b'*', m, y)];
            let mut refs = vec![m, y];
            if r > 0 {
                refs.push(r);
                extras.push(if p > t { (t, b'-', p, r) } else { (t, b'+', p, r) });
            }
            Plan { cost, refs, extras }
        })
    }

    /// Near-miss scan: for each a in the closure and op in {+, -, *}, the b in the closure that
    /// makes p = a op b closest to t (monotone two pointers over the sorted closure).
    /// Returns the best candidates as (est, a, op, b, p) with t = p ± |t - p|, ranked by
    /// est = new nodes for a and b + 1 + (residual cost estimate + 1 when p != t).
    fn near_scan(&mut self, t: u64, keep: usize) -> Vec<(f64, u64, u8, u64, u64)> {
        self.clo.ensure_sorted();
        let c = &self.clo;
        let a = &c.sorted;
        let n = a.len();
        let mut out: Vec<(f64, u64, u8, u64, u64)> = Vec::new();
        let worst = Cell::new(f64::INFINITY);
        let p = &self.p;
        let est_r = |r: u64| -> f64 {
            if r == 0 {
                return 0.0;
            }
            match c.node(r) {
                Some(nr) => union_count(&c.clos(nr)) as f64 + 1.0,
                None => {
                    let bits = 64.0 - r.leading_zeros() as f64;
                    1.0 + p.unk_base + ((bits - p.unk_free_bits).max(0.0) / p.unk_rate)
                }
            }
        };
        let push = |est: f64, x: u64, op: u8, y: u64, pv: u64, out: &mut Vec<(f64, u64, u8, u64, u64)>| {
            if out.len() < keep || est < worst.get() {
                out.push((est, x, op, y, pv));
                if out.len() >= keep * 4 {
                    out.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
                    out.truncate(keep);
                    worst.set(out[keep - 1].0);
                }
            }
        };
        let sc = &c.sclos;
        let consider = |ix: usize, op: u8, iy: usize, out: &mut Vec<(f64, u64, u8, u64, u64)>| {
            let (x, y) = (a[ix], a[iy]);
            let pv = match apply(op, x, y) {
                Some(v) if v <= c.limit => v,
                _ => return,
            };
            if pv == t {
                return; // exact hits are found by fast/deep
            }
            let (cx, cy) = (sc[ix], sc[iy]);
            let base = union_count(&[cx[0], cx[1], cy[0], cy[1]]) as f64 + 1.0;
            if out.len() >= keep && base + 1.0 >= worst.get() {
                return;
            }
            let r = if pv > t { pv - t } else { t - pv };
            push(base + est_r(r), x, op, y, pv, out);
        };
        if n == 0 {
            return out;
        }
        // sums: a[i] + a[j] ~ t, i ascending, j descending
        let mut j = n - 1;
        for i in 0..n {
            let x = a[i];
            if x >= t {
                break;
            }
            let want = t - x;
            while j > 0 && a[j - 1] >= want {
                j -= 1;
            }
            for k in [j.wrapping_sub(1), j] {
                if k < n && k >= i {
                    consider(i, b'+', k, &mut out);
                }
            }
        }
        // differences: a[i] - a[j] ~ t with a[i] > t, j ascending with i
        let mut j = 0usize;
        for i in 0..n {
            let x = a[i];
            if x <= t {
                continue;
            }
            let want = x - t;
            while j + 1 < n && a[j] < want {
                j += 1;
            }
            for k in [j.wrapping_sub(1), j] {
                if k < n && a[k] < x {
                    consider(i, b'-', k, &mut out);
                }
            }
        }
        // products: a[i] * a[j] ~ t, i ascending, j descending, a[i] <= a[j]
        let mut j = n - 1;
        for i in 0..n {
            let x = a[i];
            if x < 2 {
                continue;
            }
            let want = t / x;
            if want < x {
                break;
            }
            while j > 0 && a[j - 1] >= want {
                j -= 1;
            }
            for k in [j.wrapping_sub(1), j, j + 1] {
                if k < n && a[k] >= x && a[k] >= 2 {
                    consider(i, b'*', k, &mut out);
                }
            }
        }
        out.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
        out.truncate(keep);
        out
    }

    /// Deep search: two-pointer sums/differences over the whole closure, m*q±r scan, division.
    fn deep(&mut self, t: u64) -> (Option<Plan>, Vec<(f64, u64, u64, u64, bool)>) {
        self.clo.ensure_sorted();
        let c = &self.clo;
        let a = &c.sorted;
        let mut best: Option<Plan> = None;
        let consider = |cost: u32, refs: Vec<u64>, extras: Deriv, best: &mut Option<Plan>| {
            if best.as_ref().map_or(true, |b| cost < b.cost) {
                *best = Some(Plan { cost, refs, extras });
            }
        };
        // sums u + w = t
        let hi_idx = a.partition_point(|&x| x < t);
        if hi_idx > 0 {
            let (mut i, mut j) = (0usize, hi_idx - 1);
            while i <= j {
                let s = a[i] + a[j];
                if s == t {
                    let ni = c.node(a[i]).unwrap();
                    let nj = c.node(a[j]).unwrap();
                    let ci = c.clos(ni);
                    let cj = c.clos(nj);
                    let cost = union_count(&[ci[0], ci[1], cj[0], cj[1]]) + 1;
                    consider(cost, vec![a[i], a[j]], vec![(t, b'+', a[i], a[j])], &mut best);
                    i += 1;
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                } else if s < t {
                    i += 1;
                } else {
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                }
            }
        }
        // differences w - u = t
        {
            let mut j = 0usize;
            for i in 0..a.len() {
                let w = match a[i].checked_add(t) {
                    Some(w) if w <= c.limit => w,
                    _ => break,
                };
                while j < a.len() && a[j] < w {
                    j += 1;
                }
                if j >= a.len() {
                    break;
                }
                if a[j] == w {
                    let ni = c.node(a[i]).unwrap();
                    let nj = c.node(w).unwrap();
                    let ci = c.clos(ni);
                    let cj = c.clos(nj);
                    let cost = union_count(&[ci[0], ci[1], cj[0], cj[1]]) + 1;
                    consider(cost, vec![w, a[i]], vec![(t, b'-', w, a[i])], &mut best);
                }
            }
        }
        // division t = u / w, u = t*w
        for &w in a.iter() {
            if w < 2 {
                continue;
            }
            let u = match t.checked_mul(w) {
                Some(u) if u <= c.limit => u,
                _ => break,
            };
            if let Some(nu) = c.node(u) {
                let nw = c.node(w).unwrap();
                let cu = c.clos(nu);
                let cw = c.clos(nw);
                let cost = union_count(&[cu[0], cu[1], cw[0], cw[1]]) + 1;
                consider(cost, vec![u, w], vec![(t, b'/', u, w)], &mut best);
            }
        }
        // m-scan: t = m*q + r or m*(q+1) - r'
        let p = &self.p;
        let unk = |x: u64| -> f64 {
            let bits = 64.0 - x.leading_zeros() as f64;
            p.unk_base + ((bits - p.unk_free_bits).max(0.0) / p.unk_rate)
        };
        let mut cands: Vec<(f64, u64, u64, u64, bool)> = Vec::new(); // (est, m, q, r, minus)
        let mut worst = f64::INFINITY;
        let topk = p.topk;
        let tlim = t / 2;
        for (mi, &m) in a.iter().enumerate() {
            if m < 2 {
                continue;
            }
            if m > tlim {
                break;
            }
            let q = t / m;
            let r = t - q * m;
            let cm = c.sclos[mi];
            for minus in [false, true] {
                let (qq, rr) = if !minus {
                    (q, r)
                } else {
                    if r == 0 {
                        continue;
                    }
                    match m.checked_mul(q + 1) {
                        Some(x) if x <= c.limit => (q + 1, m - r),
                        _ => continue,
                    }
                };
                let nq = c.node(qq);
                let nr = if rr == 0 { None } else { c.node(rr) };
                let extra_ops = 1 + (rr > 0) as u32;
                if let (Some(nq), true) = (nq, rr == 0 || nr.is_some()) {
                    let cq = c.clos(nq);
                    let cr = nr.map_or([0, 0], |n| c.clos(n));
                    let cost = union_count(&[cm[0], cm[1], cq[0], cq[1], cr[0], cr[1]]) + extra_ops;
                    if best.as_ref().map_or(true, |b| cost < b.cost) {
                        let prod = m * qq;
                        let mut extras: Deriv = vec![(prod, b'*', m, qq)];
                        let mut refs = vec![m, qq];
                        if rr > 0 {
                            refs.push(rr);
                            extras.push(if minus { (t, b'-', prod, rr) } else { (t, b'+', prod, rr) });
                        }
                        // product might already be in the map; keep it simple
                        consider(cost, refs, extras, &mut best);
                    }
                } else {
                    // fallback candidate estimate
                    let em = union_count(&[cm[0], cm[1]]) as f64;
                    let eq = nq.map_or_else(|| unk(qq), |n| n.lvl as f64);
                    let er = if rr == 0 { 0.0 } else { nr.map_or_else(|| unk(rr), |n| n.lvl as f64) };
                    let est = em + eq + er + extra_ops as f64;
                    if cands.len() < topk || est < worst {
                        cands.push((est, m, qq, rr, minus));
                        if cands.len() > topk * 4 {
                            cands.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                            cands.truncate(topk);
                            worst = cands[topk - 1].0;
                        }
                    }
                }
            }
        }
        cands.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        cands.truncate(topk);
        (best, cands)
    }

    fn rebuild(&mut self) {
        let t0 = Instant::now();
        let s = self.live();
        self.clo.build(&s, true);
        prof(0, t0);
    }

    /// Estimated cost of x with the current closure (fast search), else bit estimate.
    fn est_cost(&self, x: u64) -> f64 {
        if x == 0 {
            return 0.0;
        }
        let t0 = Instant::now();
        let f = self.fast(x);
        prof(4, t0);
        match f {
            Some(p) => p.cost as f64,
            None => {
                let bits = 64.0 - x.leading_zeros() as f64;
                self.p.unk_base + 1.0 + ((bits - self.p.unk_free_bits).max(0.0) / self.p.unk_rate)
            }
        }
    }

    fn binary_build(&mut self, t: u64) {
        // generic, always-valid fallback: build 1 then double-and-add.
        if self.find(1).is_none() {
            let s = self.live()[0];
            self.emit(b'/', s, s, 1, &[]);
        }
        self.pins.push(1);
        let bits = 64 - t.leading_zeros();
        let mut acc = 1u64;
        for k in (0..bits - 1).rev() {
            let nv = acc * 2;
            if self.find(nv).is_none() {
                self.emit(b'+', acc, acc, nv, &[acc, 1]);
            }
            acc = nv;
            if (t >> k) & 1 == 1 {
                let nv = acc + 1;
                if self.find(nv).is_none() {
                    self.emit(b'+', acc, 1, nv, &[acc, 1]);
                }
                acc = nv;
            }
        }
        self.pins.pop();
    }

    fn build_rec(&mut self, t: u64, depth: u32) {
        let before = self.prog.len();
        self.build_rec_inner(t, depth);
        if self.p.cal {
            eprintln!("cal bits={} depth={} cost={}", 64 - t.leading_zeros(), depth, self.prog.len() - before);
        }
    }

    fn build_rec_inner(&mut self, t: u64, depth: u32) {
        if self.find(t).is_some() {
            return;
        }
        self.rebuild();
        let mut best = self.fast(t);
        let need_deep = best.as_ref().map_or(true, |b| b.cost > 3);
        let mut cands = Vec::new();
        if need_deep && self.p.deep {
            let t0 = Instant::now();
            let (b2, c2) = self.deep(t);
            prof(1, t0);
            if let Some(b2) = b2 {
                if best.as_ref().map_or(true, |b| b2.cost < b.cost) {
                    best = Some(b2);
                }
            }
            cands = c2;
            let bc = best.as_ref().map_or(u32::MAX, |b| b.cost);
            if bc > 5 && self.p.window {
                let t0 = Instant::now();
                let w = self.window_scan(t, self.p.rshift, bc);
                prof(2, t0);
                if let Some(b3) = w {
                    best = Some(b3);
                }
            }
        }
        if self.p.debug {
            eprintln!("  t={} n_s={} l1={} all={} best={:?}", t, self.clo.n_s, self.clo.l1_end, self.clo.nodes.len(), best.as_ref().map(|b| b.cost));
        }
        let mut choices: Vec<(f64, Choice)> = Vec::new();
        if let Some(b) = best {
            choices.push((b.cost as f64 - self.p.exact_bias, Choice::Exact(b)));
        }
        if depth < 40 {
            for &(_, m, q, r, minus) in cands.iter() {
                let nm = self.clo.node(m).unwrap();
                let cm = self.clo.clos(nm);
                let em = union_count(&[cm[0], cm[1]]) as f64;
                let est = em + self.est_cost(q) + self.est_cost(r) + 1.0 + (r > 0) as u32 as f64;
                choices.push((est, Choice::Fb(m, q, r, minus)));
            }
            let exact_cost = choices.first().map_or(u32::MAX, |c| match &c.1 {
                Choice::Exact(b) => b.cost,
                _ => u32::MAX,
            });
            if self.p.near > 0 && exact_cost > 4 {
                let t0 = Instant::now();
                let cands = self.near_scan(t, self.p.near);
                prof(3, t0);
                for &(_, x, op, y, pv) in cands.iter() {
                    let r = if pv > t { pv - t } else { t - pv };
                    let nx = self.clo.node(x).unwrap();
                    let ny = self.clo.node(y).unwrap();
                    let (cx, cy) = (self.clo.clos(nx), self.clo.clos(ny));
                    let est = union_count(&[cx[0], cx[1], cy[0], cy[1]]) as f64 + 2.0 + self.est_cost(r)
                        - if self.p.prefer_near { 0.01 } else { -0.01 };
                    choices.push((est, Choice::Near(x, op, y, pv)));
                }
            }
        }
        if choices.is_empty() {
            self.binary_build(t);
            return;
        }
        choices.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let k = if depth < self.p.look_depth { self.p.look_k.min(choices.len()) } else { 1 };
        if k > 1 && self.p.look_mix {
            // keep the exact plan plus the best few of each decomposition kind
            let per = (k + 1) / 2;
            let (mut nf, mut nn) = (0usize, 0usize);
            let mut kept = Vec::new();
            for (e, c) in choices.into_iter() {
                let keep = match &c {
                    Choice::Exact(_) => true,
                    Choice::Fb(..) => {
                        nf += 1;
                        nf <= per
                    }
                    Choice::Near(..) => {
                        nn += 1;
                        nn <= per
                    }
                };
                if keep {
                    kept.push((e, c));
                }
            }
            choices = kept;
        }
        let k = if k > 1 && self.p.look_mix { choices.len() } else { k };
        if k <= 1 {
            let c = choices.swap_remove(0).1;
            self.apply_choice(c, t, depth);
            return;
        }
        // lookahead: build each of the k best choices, keep the cheapest outcome
        let snap = self.snapshot();
        let mut best_out: Option<(f64, Snapshot)> = None;
        for (_, c) in choices.into_iter().take(k) {
            self.rebuild();
            self.apply_choice(c, t, depth);
            let mut cost = (self.prog.len() - snap.prog_len) as f64;
            if self.p.tie_w > 0.0 {
                // tie-break: prefer leaving small values in the pool (mean bit length of live values)
                let bits: u32 = self.regs.iter().filter(|&&x| x != 0).map(|x| 64 - x.leading_zeros()).sum();
                cost += self.p.tie_w * bits as f64 / (NREG as f64 * 64.0);
            }
            if best_out.as_ref().map_or(true, |b| cost < b.0) {
                best_out = Some((cost, self.snapshot_full(snap.prog_len)));
            }
            self.restore(&snap);
        }
        let (_, b) = best_out.unwrap();
        self.restore(&b);
    }

    fn snapshot(&self) -> Snapshot {
        self.snapshot_full(self.prog.len())
    }

    fn snapshot_full(&self, base: usize) -> Snapshot {
        Snapshot {
            regs: self.regs,
            last: self.last,
            clock: self.clock,
            prog_len: base,
            tail: self.prog[base..].to_vec(),
            remaining: self.remaining.clone(),
            pins: self.pins.clone(),
        }
    }

    fn restore(&mut self, s: &Snapshot) {
        self.regs = s.regs;
        self.last = s.last;
        self.clock = s.clock;
        self.prog.truncate(s.prog_len);
        self.prog.extend_from_slice(&s.tail);
        self.remaining = s.remaining.clone();
        self.pins = s.pins.clone();
    }

    /// Execute one decomposition choice for t (the closure must match the current state).
    fn apply_choice(&mut self, c: Choice, t: u64, depth: u32) {
        match c {
            Choice::Exact(b) => {
                let d = self.clo.materialize(&b);
                self.commit(&d);
            }
            Choice::Near(x, op, y, pv) => {
                // pv as an extra step so commit protects x and y while either is being built
                let plan = Plan { cost: 0, refs: vec![x, y], extras: vec![(pv, op, x, y)] };
                let d = self.clo.materialize(&plan);
                self.commit(&d);
                self.pins.push(pv);
                let r = if pv > t { pv - t } else { t - pv };
                self.build_rec(r, depth + 1);
                self.pins.pop();
                if pv > t {
                    self.emit(b'-', pv, r, t, &[pv, r]);
                } else {
                    self.emit(b'+', pv, r, t, &[pv, r]);
                }
            }
            Choice::Fb(m, q, r, minus) => {
                let pm = self.fast(m).unwrap();
                let d = self.clo.materialize(&pm);
                self.commit(&d);
                self.pins.push(m);
                self.build_rec(q, depth + 1);
                self.pins.push(q);
                if r > 0 {
                    self.build_rec(r, depth + 1);
                }
                self.pins.pop();
                self.pins.pop();
                let prod = m * q;
                if q > 1 {
                    self.emit(b'*', m, q, prod, &[m, q, r]);
                }
                if r > 0 {
                    if minus {
                        self.emit(b'-', prod, r, t, &[prod, r]);
                    } else {
                        self.emit(b'+', prod, r, t, &[prod, r]);
                    }
                }
            }
        }
    }

    fn solve(&mut self, targets: &[u64]) {
        let order_targets: Vec<u64> = {
            let mut v: Vec<u64> = targets.iter().cloned().filter(|t| self.remaining.contains(t)).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        while !self.remaining.is_empty() {
            self.rebuild();
            let mut best: Option<(u32, u64, Plan)> = None;
            for &t in order_targets.iter() {
                if !self.remaining.contains(&t) {
                    continue;
                }
                if let Some(p) = self.fast(t) {
                    if best.as_ref().map_or(true, |b| p.cost < b.0) {
                        best = Some((p.cost, t, p));
                    }
                }
            }
            if let Some((cost, _, p)) = &best {
                if *cost <= self.p.fast_th {
                    if self.p.debug {
                        eprintln!("fast t={} cost={}", best.as_ref().unwrap().1, cost);
                    }
                    let d = self.clo.materialize(p);
                    self.commit(&d);
                    continue;
                }
            }
            let t = match self.p.order {
                1 => *order_targets.iter().rev().find(|t| self.remaining.contains(t)).unwrap(),
                2 => {
                    // alternate smallest / largest remaining
                    let lo = *order_targets.iter().find(|t| self.remaining.contains(t)).unwrap();
                    let hi = *order_targets.iter().rev().find(|t| self.remaining.contains(t)).unwrap();
                    if self.remaining.len() % 2 == 0 { lo } else { hi }
                }
                3 => {
                    // pseudo-random order from a seed
                    let rem: Vec<u64> = order_targets.iter().cloned().filter(|t| self.remaining.contains(t)).collect();
                    self.rng ^= self.rng << 13;
                    self.rng ^= self.rng >> 7;
                    self.rng ^= self.rng << 17;
                    rem[(self.rng % rem.len() as u64) as usize]
                }
                _ => *order_targets.iter().find(|t| self.remaining.contains(t)).unwrap(),
            };
            let before = self.prog.len();
            self.build_rec(t, 0);
            if self.p.debug {
                eprintln!("deep t={} bits={} cost={} live={}", t, 64 - t.leading_zeros(), self.prog.len() - before, self.live().len());
                let pool: Vec<String> = self.live().iter().map(|x| x.to_string()).collect();
                eprintln!("pool {}", pool.join(" "));
            }
        }
    }
}

fn parse_line(s: &str) -> Vec<u64> {
    s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
}

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let lines: Vec<&str> = input.lines().collect();
    let limit: u64 = lines[0].trim().parse().unwrap();
    let start = parse_line(lines[1]);
    let targets = parse_line(lines[2]);
    let mut p = Params::default();
    if lines.len() > 3 {
        for kv in lines[3].split_whitespace() {
            let mut it = kv.splitn(2, '=');
            let k = it.next().unwrap();
            let v = it.next().unwrap_or("");
            match k {
                "fast_th" => p.fast_th = v.parse().unwrap(),
                "deep" => p.deep = v == "1",
                "unk_base" => p.unk_base = v.parse().unwrap(),
                "unk_rate" => p.unk_rate = v.parse().unwrap(),
                "unk_free_bits" => p.unk_free_bits = v.parse().unwrap(),
                "topk" => p.topk = v.parse().unwrap(),
                "order" => p.order = v.parse().unwrap(),
                "rshift" => p.rshift = v.parse().unwrap(),
                "near" => p.near = v.parse().unwrap(),
                "exact_bias" => p.exact_bias = v.parse().unwrap(),
                "prefer_near" => p.prefer_near = v == "1",
                "look_k" => p.look_k = v.parse().unwrap(),
                "look_depth" => p.look_depth = v.parse().unwrap(),
                "look_mix" => p.look_mix = v == "1",
                "seed" => p.seed = v.parse().unwrap(),
                "evict" => p.evict = v.parse().unwrap(),
                "evict_w" => p.evict_w = v.parse().unwrap(),
                "window" => p.window = v == "1",
                "tie_w" => p.tie_w = v.parse().unwrap(),
                "evict_u" => p.evict_u = v.parse().unwrap(),
                _ => panic!("unknown param {}", k),
            }
        }
    }
    let mut regs = [0u64; NREG];
    for (i, &v) in start.iter().enumerate() {
        regs[i] = v;
    }
    let mut remaining: HashSet<u64> = targets.iter().cloned().collect();
    for v in &start {
        remaining.remove(v);
    }
    let mut s = Solver {
        limit,
        regs,
        last: [0; NREG],
        clock: 0,
        start: start.clone(),
        pins: Vec::new(),
        targets: { let mut v = targets.clone(); v.sort_unstable(); v },
        prog: Vec::new(),
        remaining,
        rng: 0x9E37_79B9_7F4A_7C15 ^ p.seed.wrapping_mul(0xD6E8_FEB8_6659_FD93),
        clo: Clo::new(limit),
        p,
    };
    let t0 = Instant::now();
    s.solve(&targets);
    prof(7, t0);
    if std::env::var("FM_PROF").is_ok() {
        PROF.with(|p| eprintln!("prof rebuild={:.2} deep={:.2} window={:.2} near={:.2} est={:.2} builds={} sort={:.2} total={:.2}", p[0].get(), p[1].get(), p[2].get(), p[3].get(), p[4].get(), p[5].get(), p[6].get(), p[7].get()));
    }
    let out = io::stdout();
    let mut w = io::BufWriter::new(out.lock());
    for (op, i, j, d) in &s.prog {
        writeln!(w, "{} {} {} {}", *op as char, i, j, d).unwrap();
    }
}
