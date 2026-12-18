//! Search engine: cheap sets, exact MITM, approximate splits, register machine.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

pub const OPS: [&str; 4] = ["+", "-", "*", "/"];
pub const NREG: usize = 48;
const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
const DIV: u8 = 3;

/// splitmix-style hasher for u64 keys (no external crates).
#[derive(Default, Clone, Copy)]
pub struct FxH(u64);
impl Hasher for FxH {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(5) ^ *b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxH>>;
pub type FxSet<K> = HashSet<K, BuildHasherDefault<FxH>>;

#[derive(Clone, Debug)]
pub struct Opts {
    pub depth: u32,
    pub top_k: usize,
    pub sub_k: usize,
    pub est_a: f32,
    pub est_b: f32,
    pub cheap_ok: u32,
    pub allow5: bool,
    pub l2: bool,
    /// 0 = legacy split search, 1 = memoised branch search with division descent
    pub mode: u32,
    /// branching factor in mode 1 below the top level
    pub beam: usize,
    /// target choice: 0 = smallest uncovered, 1 = cheapest estimated over all uncovered
    pub pick: u32,
    /// depth of the screening search over all uncovered targets
    pub screen_depth: u32,
    /// how many screened targets get the full search
    pub shortlist: usize,
    /// top level: division descent over all cheap values, not only pool and one-op values
    pub top_div_all: bool,
    /// eviction: 0 = LRU, 1 = keep start values, prefer values recomputable in one op
    pub evict: u32,
    /// top level: product search c*q over all cheap c (else pool and one-op values only)
    pub top_b_all: bool,
    /// pools smaller than this get `small_boost` extra depth
    pub small_pool: usize,
    pub small_boost: u32,
    /// eviction keeps values that uncovered targets are near multiples of
    pub keep_useful: bool,
    pub seed: u32,
    pub seed_mode: u32,
    pub seed_small: u32,
    pub seed_mode_small: u32,
    /// max start value above which a puzzle counts as big-start
    pub big_start: u64,
    /// division descent with a recursive remainder (t = c*X +- R)
    pub div2: bool,
    pub div2_small: bool,
    /// eviction prefers values never used as an operand
    pub use_weight: bool,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { depth: 2, top_k: 12, sub_k: 6, est_a: 1.0, est_b: 1.0 / 7.0, cheap_ok: 4, allow5: true, l2: true, mode: 1, beam: 4, pick: 1, screen_depth: 0, shortlist: 2, top_div_all: true, evict: 12, top_b_all: true, small_pool: 12, small_boost: 2, keep_useful: true, seed: 4, seed_mode: 1, seed_small: 0, seed_mode_small: 1, big_start: 64, div2: false, div2_small: false, use_weight: false }
    }
}
impl Opts {
    pub fn set(&mut self, k: &str, v: &str) {
        match k {
            "depth" => self.depth = v.parse().expect("depth"),
            "top_k" => self.top_k = v.parse().expect("top_k"),
            "sub_k" => self.sub_k = v.parse().expect("sub_k"),
            "est_a" => self.est_a = v.parse().expect("est_a"),
            "est_b" => self.est_b = v.parse().expect("est_b"),
            "cheap_ok" => self.cheap_ok = v.parse().expect("cheap_ok"),
            "allow5" => self.allow5 = v == "1",
            "l2" => self.l2 = v == "1",
            "mode" => self.mode = v.parse().expect("mode"),
            "beam" => self.beam = v.parse().expect("beam"),
            "pick" => self.pick = v.parse().expect("pick"),
            "screen_depth" => self.screen_depth = v.parse().expect("screen_depth"),
            "shortlist" => self.shortlist = v.parse().expect("shortlist"),
            "top_div_all" => self.top_div_all = v == "1",
            "evict" => self.evict = v.parse().expect("evict"),
            "top_b_all" => self.top_b_all = v == "1",
            "small_pool" => self.small_pool = v.parse().expect("small_pool"),
            "small_boost" => self.small_boost = v.parse().expect("small_boost"),
            "keep_useful" => self.keep_useful = v == "1",
            "seed" => self.seed = v.parse().expect("seed"),
            "seed_mode" => self.seed_mode = v.parse().expect("seed_mode"),
            "seed_small" => self.seed_small = v.parse().expect("seed_small"),
            "seed_mode_small" => self.seed_mode_small = v.parse().expect("seed_mode_small"),
            "big_start" => self.big_start = v.parse().expect("big_start"),
            "div2" => self.div2 = v == "1",
            "div2_small" => self.div2_small = v == "1",
            "use_weight" => self.use_weight = v == "1",
            _ => panic!("unknown option {k}"),
        }
    }
}

#[inline]
pub fn apply(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    let v = match op {
        ADD => a as u128 + b as u128,
        SUB => {
            if a > b {
                (a - b) as u128
            } else {
                return None;
            }
        }
        MUL => a as u128 * b as u128,
        _ => {
            if b != 0 && a % b == 0 {
                (a / b) as u128
            } else {
                return None;
            }
        }
    };
    if v == 0 || v > lim as u128 {
        None
    } else {
        Some(v as u64)
    }
}

/// Recipe of a cheap value: value = a op b (cost 0 means it is live in a register).
#[derive(Clone, Copy, Debug)]
pub struct Rec {
    pub op: u8,
    pub cost: u8,
    pub a: u64,
    pub b: u64,
}

pub struct Cheap {
    pub lim: u64,
    pub map: FxMap<u64, Rec>,
    pub sorted: Vec<u64>,
    /// cost of sorted[i]
    pub sorted_cost: Vec<u8>,
    /// pool U L1
    pub small: Vec<u64>,
    pub l2: Vec<u64>,
}

impl Cheap {
    pub fn build(pool: &[u64], lim: u64, with_l2: bool) -> Cheap {
        let n = pool.len();
        let mut map: FxMap<u64, Rec> = FxMap::default();
        map.reserve(if with_l2 { n * n * n * 6 + 1024 } else { n * n * 3 + 64 });
        for &p in pool {
            map.insert(p, Rec { op: 255, cost: 0, a: 0, b: 0 });
        }
        let mut small: Vec<u64> = pool.to_vec();
        for i in 0..n {
            for j in i..n {
                let (a, b) = if pool[i] >= pool[j] { (pool[i], pool[j]) } else { (pool[j], pool[i]) };
                for op in 0..4u8 {
                    if let Some(v) = apply(op, a, b, lim) {
                        if let std::collections::hash_map::Entry::Vacant(e) = map.entry(v) {
                            e.insert(Rec { op, cost: 1, a, b });
                            small.push(v);
                        }
                    }
                }
            }
        }
        let mut l2 = Vec::new();
        if with_l2 {
            let l1: Vec<u64> = small[n..].to_vec();
            for &x in &l1 {
                for k in 0..=n {
                    let p = if k < n { pool[k] } else { x };
                    let (a, b) = if x >= p { (x, p) } else { (p, x) };
                    for op in 0..4u8 {
                        if let Some(v) = apply(op, a, b, lim) {
                            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(v) {
                                e.insert(Rec { op, cost: 2, a, b });
                                l2.push(v);
                            }
                        }
                    }
                }
            }
        }
        let mut sorted: Vec<u64> = map.keys().copied().collect();
        sorted.sort_unstable();
        let sorted_cost: Vec<u8> = sorted.iter().map(|v| map[v].cost).collect();
        Cheap { lim, map, sorted, sorted_cost, small, l2 }
    }
    #[inline]
    pub fn cost(&self, v: u64) -> Option<u32> {
        self.map.get(&v).map(|r| r.cost as u32)
    }
}

#[derive(Clone, Debug)]
pub enum Plan {
    Leaf(u64),
    Op { op: u8, v: u64, l: Rc<Plan>, r: Rc<Plan> },
}
impl Plan {
    pub fn val(&self) -> u64 {
        match self {
            Plan::Leaf(v) => *v,
            Plan::Op { v, .. } => *v,
        }
    }
    fn op(op: u8, l: Plan, r: Plan, lim: u64) -> Plan {
        let v = apply(op, l.val(), r.val(), lim).expect("invalid plan op");
        Plan::Op { op, v, l: Rc::new(l), r: Rc::new(r) }
    }
}

#[derive(Clone, Debug)]
pub struct Found {
    pub cost: u32,
    pub plan: Plan,
}

/// Enumerate a with (a op b == t) or (b op a == t). Callback gets (a, op, a_is_left).
#[inline]
fn preimages(t: u64, b: u64, lim: u64, mut f: impl FnMut(u64, u8, bool)) {
    if t > b {
        f(t - b, ADD, true);
    }
    if (t as u128 + b as u128) <= lim as u128 {
        f(t + b, SUB, true);
    }
    if b > t {
        f(b - t, SUB, false);
    }
    if b > 1 && t % b == 0 {
        f(t / b, MUL, true);
    }
    if b > 1 && (t as u128 * b as u128) <= lim as u128 {
        f(t * b, DIV, true);
    }
    if t > 1 && b % t == 0 && b / t > 1 {
        f(b / t, DIV, false);
    }
}

fn mk(op: u8, a: u64, b: u64, a_left: bool, lim: u64) -> Plan {
    if a_left {
        Plan::op(op, Plan::Leaf(a), Plan::Leaf(b), lim)
    } else {
        Plan::op(op, Plan::Leaf(b), Plan::Leaf(a), lim)
    }
}

/// Exact search: cost <= 4 always, cost 5 via L2 x L2 when allow5.
pub fn exact(ch: &Cheap, t: u64, allow5: bool) -> Option<Found> {
    if let Some(c) = ch.cost(t) {
        return Some(Found { cost: c, plan: Plan::Leaf(t) });
    }
    let lim = ch.lim;
    let mut best: Option<(u32, u8, u64, u64, bool)> = None;
    let consider = |c: u32, op: u8, a: u64, b: u64, al: bool, best: &mut Option<(u32, u8, u64, u64, bool)>| {
        if best.map_or(true, |x| c < x.0) {
            *best = Some((c, op, a, b, al));
        }
    };
    if t % 2 == 0 {
        if let Some(c) = ch.cost(t / 2) {
            consider(c + 1, ADD, t / 2, t / 2, true, &mut best);
        }
    }
    let s = isqrt(t);
    if s * s == t {
        if let Some(c) = ch.cost(s) {
            consider(c + 1, MUL, s, s, true, &mut best);
        }
    }
    for &b in &ch.small {
        let cb = ch.map[&b].cost as u32;
        preimages(t, b, lim, |a, op, al| {
            if let Some(ca) = ch.cost(a) {
                consider(ca + cb + 1, op, a, b, al, &mut best);
            }
        });
        if let Some(x) = best {
            if x.0 <= 2 {
                break;
            }
        }
    }
    if best.is_none() && allow5 {
        for &b in &ch.l2 {
            let mut hit = None;
            preimages(t, b, lim, |a, op, al| {
                if hit.is_none() && ch.cost(a) == Some(2) {
                    hit = Some((a, op, al));
                }
            });
            if let Some((a, op, al)) = hit {
                best = Some((5, op, a, b, al));
                break;
            }
        }
    }
    best.map(|(c, op, a, b, al)| Found { cost: c, plan: mk(op, a, b, al, lim) })
}

pub fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    while x as u128 * x as u128 > n as u128 {
        x -= 1;
    }
    while (x + 1) as u128 * (x + 1) as u128 <= n as u128 {
        x += 1;
    }
    x
}

#[inline]
fn bits(x: u64) -> u32 {
    64 - x.leading_zeros()
}

/// Candidate split: base plan value V (cost base_cost) and residual R = |t - V|.
struct Cand {
    score: f32,
    base: Plan,
    base_cost: u32,
}

fn push_cand(cands: &mut Vec<Cand>, k: usize, c: Cand) {
    if cands.len() < k {
        cands.push(c);
        return;
    }
    let (wi, w) = cands
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap())
        .map(|(i, c)| (i, c.score))
        .unwrap();
    if c.score < w {
        cands[wi] = c;
    }
}

pub struct Solver<'a> {
    pub ch: &'a Cheap,
    pub o: &'a Opts,
}

impl<'a> Solver<'a> {
    fn est(&self, r: u64) -> f32 {
        if r == 0 {
            return 0.0;
        }
        if let Some(c) = self.ch.cost(r) {
            return c as f32;
        }
        let e = self.o.est_a + self.o.est_b * bits(r) as f32;
        e.max(3.0)
    }

    fn worst_score(cands: &[Cand], k: usize) -> f32 {
        if cands.len() < k {
            f32::INFINITY
        } else {
            cands.iter().map(|c| c.score).fold(f32::NEG_INFINITY, f32::max)
        }
    }

    /// Binary-method fallback (always valid as long as the pool is non-empty).
    pub fn fallback(&self, t: u64) -> Found {
        let lim = self.ch.lim;
        // nearest cheap value below t, then binary build of the residual from 1
        let one_cost = self.ch.cost(1).expect("1 must be cheap");
        let mut acc = Plan::Leaf(1);
        let mut cost = one_cost;
        let nb = bits(t);
        for i in (0..nb - 1).rev() {
            let shared = Rc::new(acc);
            let v = apply(ADD, shared.val(), shared.val(), lim).expect("fallback double");
            acc = Plan::Op { op: ADD, v, l: shared.clone(), r: shared };
            cost += 1;
            if (t >> i) & 1 == 1 {
                acc = Plan::op(ADD, acc, Plan::Leaf(1), lim);
                cost += 1;
            }
        }
        Found { cost, plan: acc }
    }

    pub fn solve(&self, t: u64, depth: u32, top: bool) -> Found {
        let ch = self.ch;
        let lim = ch.lim;
        let ex = exact(ch, t, top && self.o.allow5);
        if let Some(f) = &ex {
            if f.cost <= 4 {
                return f.clone();
            }
        }
        let mut best = match ex {
            Some(f) => f,
            None => self.fallback(t),
        };
        if depth == 0 {
            return best;
        }
        let k = if top { self.o.top_k } else { self.o.sub_k };
        let mut cands: Vec<Cand> = Vec::with_capacity(k + 1);
        let sorted = &ch.sorted;
        let cost_of = |v: u64| ch.map[&v].cost as u32;
        // 1) single additive neighbours
        let idx = sorted.partition_point(|&x| x < t);
        let lo = idx.saturating_sub(3);
        let hi = (idx + 3).min(sorted.len());
        for &c in &sorted[lo..hi] {
            if c == t {
                continue;
            }
            let r = c.abs_diff(t);
            let bc = cost_of(c);
            let sc = bc as f32 + 1.0 + self.est(r);
            push_cand(&mut cands, k, Cand { score: sc, base: Plan::Leaf(c), base_cost: bc });
        }
        // 2) products c*q near t, and exact divisors
        let cs: &[u64] = if top { sorted } else { &ch.small };
        for &c in cs {
            if c < 2 {
                continue;
            }
            if c as u128 * c as u128 > t as u128 {
                if top {
                    break;
                } else {
                    continue;
                }
            }
            let qt = t / c;
            let j = sorted.partition_point(|&x| x <= qt);
            let cc = cost_of(c);
            for jj in [j.wrapping_sub(1), j] {
                if jj >= sorted.len() {
                    continue;
                }
                let q = sorted[jj];
                if let Some(p) = apply(MUL, c, q, lim) {
                    let r = p.abs_diff(t);
                    let bc = cc + cost_of(q) + 1;
                    let sc = bc as f32 + if r == 0 { 0.0 } else { 1.0 + self.est(r) };
                    if sc < Self::worst_score(&cands, k) {
                        let base = Plan::op(MUL, Plan::Leaf(c), Plan::Leaf(q), lim);
                        push_cand(&mut cands, k, Cand { score: sc, base, base_cost: bc });
                    }
                }
            }
        }
        // 3) sums c1 + c2 near t (c1 from small list, c2 by binary search)
        for &c1 in &ch.small {
            if c1 >= t {
                continue;
            }
            let need = t - c1;
            let j = sorted.partition_point(|&x| x < need);
            let cc = cost_of(c1);
            for jj in [j.wrapping_sub(1), j] {
                if jj >= sorted.len() {
                    continue;
                }
                let c2 = sorted[jj];
                if let Some(p) = apply(ADD, c1, c2, lim) {
                    let r = p.abs_diff(t);
                    let bc = cc + cost_of(c2) + 1;
                    let sc = bc as f32 + if r == 0 { 0.0 } else { 1.0 + self.est(r) };
                    if sc < Self::worst_score(&cands, k) {
                        let base = Plan::op(ADD, Plan::Leaf(c1), Plan::Leaf(c2), lim);
                        push_cand(&mut cands, k, Cand { score: sc, base, base_cost: bc });
                    }
                }
            }
            // c2 - c1 near t
            let need = t + c1;
            if need <= lim {
                let j = sorted.partition_point(|&x| x < need);
                for jj in [j.wrapping_sub(1), j] {
                    if jj >= sorted.len() {
                        continue;
                    }
                    let c2 = sorted[jj];
                    if let Some(p) = apply(SUB, c2, c1, lim) {
                        let r = p.abs_diff(t);
                        let bc = cc + cost_of(c2) + 1;
                        let sc = bc as f32 + if r == 0 { 0.0 } else { 1.0 + self.est(r) };
                        if sc < Self::worst_score(&cands, k) {
                            let base = Plan::op(SUB, Plan::Leaf(c2), Plan::Leaf(c1), lim);
                            push_cand(&mut cands, k, Cand { score: sc, base, base_cost: bc });
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
        for c in cands {
            if c.base_cost as f32 + 1.0 >= best.cost as f32 && c.base.val() != t {
                continue;
            }
            let v = c.base.val();
            if v == t {
                if c.base_cost < best.cost {
                    best = Found { cost: c.base_cost, plan: c.base };
                }
                continue;
            }
            let r = v.abs_diff(t);
            let sub = self.solve(r, depth - 1, false);
            let total = c.base_cost + 1 + sub.cost;
            if total < best.cost {
                let plan = if v < t {
                    Plan::op(ADD, c.base, sub.plan, lim)
                } else {
                    Plan::op(SUB, c.base, sub.plan, lim)
                };
                best = Found { cost: total, plan };
            }
        }
        best
    }
}

/// Register machine that emits the program.
pub struct Machine {
    pub regs: [u64; NREG], // 0 = undefined
    pub loc: FxMap<u64, usize>,
    last: [u64; NREG],
    clock: u64,
    pub prog: Vec<(u8, u8, u8, u8)>,
    pub lim: u64,
    pub uncovered: FxSet<u64>,
    pub evict: u32,
    pub keep_useful: bool,
    pub use_weight: bool,
    uses: FxMap<u64, u32>,
    start: FxSet<u64>,
}

impl Machine {
    /// True if some uncovered target lies close to a multiple of v (relative residual
    /// below 2^-REL_BITS), i.e. v is a likely hidden-chain ancestor worth keeping.
    fn related(&self, v: u64) -> bool {
        const REL_BITS: u32 = 20;
        if v < 2 {
            return false;
        }
        self.uncovered.iter().any(|&t| {
            if t <= v {
                return false;
            }
            let m = t % v;
            let d = m.min(v - m);
            ((d as u128) << REL_BITS) < t as u128
        })
    }

    /// Eviction class of register r (lower = evict first).
    fn evict_class(&self, r: usize) -> u8 {
        let v = self.regs[r];
        if self.loc.get(&v) != Some(&r) {
            return 0; // duplicate copy
        }
        if self.start.contains(&v) {
            return 3;
        }
        let live: Vec<u64> = self.loc.keys().copied().filter(|&x| x != v).collect();
        for &a in &live {
            for &b in &live {
                for op in 0..4u8 {
                    if apply(op, a, b, self.lim) == Some(v) {
                        return 1;
                    }
                }
            }
        }
        2
    }
    pub fn new(start: &[u64], targets: &[u64], lim: u64) -> Machine {
        let mut m = Machine {
            regs: [0; NREG],
            loc: FxMap::default(),
            last: [0; NREG],
            clock: 0,
            prog: Vec::new(),
            lim,
            uncovered: targets.iter().copied().collect(),
            evict: 0,
            keep_useful: false,
            use_weight: false,
            uses: FxMap::default(),
            start: start.iter().copied().collect(),
        };
        for (i, &v) in start.iter().enumerate() {
            m.regs[i] = v;
            m.loc.entry(v).or_insert(i);
            m.uncovered.remove(&v);
        }
        m
    }
    pub fn live(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.loc.keys().copied().collect();
        v.sort_unstable();
        v
    }
    fn touch(&mut self, r: usize) {
        self.clock += 1;
        self.last[r] = self.clock;
    }
    fn write(&mut self, op: u8, a: u64, b: u64, v: u64, protect: &[u64]) {
        let ri = self.loc[&a];
        let rj = self.loc[&b];
        debug_assert_eq!(apply(op, a, b, self.lim), Some(v));
        self.touch(ri);
        self.touch(rj);
        *self.uses.entry(a).or_insert(0) += 1;
        *self.uses.entry(b).or_insert(0) += 1;
        let d = match (0..NREG).find(|&r| self.regs[r] == 0) {
            Some(r) => r,
            None if self.evict == 1 => (0..NREG)
                .filter(|&r| r != ri && r != rj && !protect.contains(&self.regs[r]))
                .min_by_key(|&r| (self.evict_class(r), self.last[r]))
                .expect("no evictable register"),
            None if self.evict >= 5 => (0..NREG)
                .filter(|&r| r != ri && r != rj && !protect.contains(&self.regs[r]))
                .min_by_key(|&r| {
                    let dup = self.loc.get(&self.regs[r]) != Some(&r);
                    let b = 64 - self.regs[r].leading_zeros() as u64;
                    let useful = !dup && self.keep_useful && self.related(self.regs[r]);
                    let used = if self.use_weight { self.uses.get(&self.regs[r]).copied().unwrap_or(0).min(2) } else { 0 };
                    (!dup, useful, used, 64 - b / (self.evict as u64 - 4), self.last[r])
                })
                .expect("no evictable register"),
            None if self.evict == 2 || self.evict == 3 => (0..NREG)
                .filter(|&r| r != ri && r != rj && !protect.contains(&self.regs[r]))
                .min_by_key(|&r| {
                    let dup = self.loc.get(&self.regs[r]) != Some(&r);
                    let key = if self.evict == 2 { self.regs[r] } else { u64::MAX - self.regs[r] };
                    (!dup, key, 0u64)
                })
                .expect("no evictable register"),
            None => (0..NREG)
                .filter(|&r| r != ri && r != rj && !protect.contains(&self.regs[r]))
                .min_by_key(|&r| self.last[r])
                .expect("no evictable register"),
        };
        let old = self.regs[d];
        if old != 0 && self.loc.get(&old) == Some(&d) {
            self.loc.remove(&old);
        }
        self.regs[d] = v;
        self.loc.insert(v, d);
        self.touch(d);
        self.uncovered.remove(&v);
        self.prog.push((op, ri as u8, rj as u8, d as u8));
    }
    fn emit_val(&mut self, ch: &Cheap, v: u64, protect: &mut Vec<u64>) {
        if let Some(&r) = self.loc.get(&v) {
            self.touch(r);
            return;
        }
        let rec = ch.map[&v];
        assert!(rec.cost > 0, "pool value {v} was evicted");
        self.emit_val(ch, rec.a, protect);
        protect.push(rec.a);
        self.emit_val(ch, rec.b, protect);
        protect.push(rec.b);
        self.write(rec.op, rec.a, rec.b, v, protect);
        protect.pop();
        protect.pop();
    }
    fn emit_plan(&mut self, ch: &Cheap, p: &Plan, protect: &mut Vec<u64>) {
        match p {
            Plan::Leaf(v) => self.emit_val(ch, *v, protect),
            Plan::Op { op, v, l, r } => {
                if self.loc.contains_key(v) {
                    return;
                }
                self.emit_plan(ch, l, protect);
                protect.push(l.val());
                self.emit_plan(ch, r, protect);
                protect.push(r.val());
                if !self.loc.contains_key(v) {
                    // l may have been recomputed/evicted? protected, so still live.
                    self.write(*op, l.val(), r.val(), *v, protect);
                }
                protect.pop();
                protect.pop();
            }
        }
    }
    pub fn run_plan(&mut self, ch: &Cheap, p: &Plan) {
        // protect every pool (cost-0) value the plan depends on
        let mut protect = Vec::new();
        collect_pool(ch, p, &mut protect, &mut FxSet::default());
        protect.sort_unstable();
        protect.dedup();
        self.emit_plan(ch, p, &mut protect);
    }
}

fn collect_pool(ch: &Cheap, p: &Plan, out: &mut Vec<u64>, seen: &mut FxSet<u64>) {
    if !seen.insert(p.val()) {
        return;
    }
    match p {
        Plan::Leaf(v) => collect_pool_val(ch, *v, out),
        Plan::Op { l, r, .. } => {
            collect_pool(ch, l, out, seen);
            collect_pool(ch, r, out, seen);
        }
    }
}
fn collect_pool_val(ch: &Cheap, v: u64, out: &mut Vec<u64>) {
    let rec = ch.map[&v];
    if rec.cost == 0 {
        out.push(v);
    } else {
        collect_pool_val(ch, rec.a, out);
        collect_pool_val(ch, rec.b, out);
    }
}

pub fn solve_puzzle(start: &[u64], targets: &[u64], lim: u64, o: &Opts) -> Vec<(u8, u8, u8, u8)> {
    let mut m = Machine::new(start, targets, lim);
    m.evict = o.evict;
    m.keep_useful = o.keep_useful;
    m.use_weight = o.use_weight;
    // Optional seeding: emit `seed` one-op values before the targets.
    // Seeds pay off only when there are many targets to share them: scale by count.
    const SEED_REF_TARGETS: usize = 30;
    // Large start values (the 'independent' generator) lack small numbers; seed rules differ.
    let big_start = start.iter().copied().max().unwrap_or(0) > o.big_start;
    let (seed, seed_mode) = if big_start { (o.seed, o.seed_mode) } else { (o.seed_small, o.seed_mode_small) };
    let n_seed = (seed as usize * m.uncovered.len() + SEED_REF_TARGETS / 2) / SEED_REF_TARGETS;
    for _ in 0..n_seed {
        let pool = m.live();
        let ch = Cheap::build(&pool, lim, false);
        let mut l1: Vec<u64> = ch.small.iter().copied().filter(|v| ch.cost(*v) == Some(1)).collect();
        if l1.is_empty() {
            break;
        }
        l1.sort_unstable();
        let n = l1.len();
        let v = match seed_mode {
            0 => l1[n - 1],
            1 => l1[n / 2],
            2 => l1[0],
            // spread: walk quantiles 1/4, 1/2, 3/4, ... by seed index
            _ => l1[(n * (1 + (m.prog.len() % 3))) / 4],
        };
        m.run_plan(&ch, &Plan::Leaf(v));
    }
    let mut tm = [0f64; 3];
    let mut steps = 0;
    while !m.uncovered.is_empty() {
        steps += 1;
        let pool = m.live();
        let t0 = std::time::Instant::now();
        let ch = Cheap::build(&pool, lim, o.l2);
        tm[0] += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let mut unc: Vec<u64> = m.uncovered.iter().copied().collect();
        unc.sort_unstable();
        let mut best: Option<Found> = None;
        for &t in &unc {
            if let Some(f) = exact(&ch, t, false) {
                if best.as_ref().map_or(true, |b| f.cost < b.cost) {
                    best = Some(f);
                }
            }
        }
        let chosen = match best {
            Some(f) if f.cost <= o.cheap_ok => f,
            _ if o.mode == 1 => {
                // Screen every uncovered target with the cheap search, then run the full
                // search on the `shortlist` best and keep the cheapest.
                let mut quick = crate::search::Search::new(&ch, o);
                let mut scr: Vec<(u32, u64)> = unc.iter().map(|&t| (quick.go(t, o.screen_depth, false).cost, t)).collect();
                scr.sort_unstable();
                tm[1] += t0.elapsed().as_secs_f64();
                // Small pools give small cheap sets: search them deeper and wider.
                let boosted;
                let oo = if pool.len() < o.small_pool {
                    let mut b = o.clone();
                    b.depth += o.small_boost;
                    b.beam += o.small_boost as usize * 2;
                    b.top_k *= 2;
                    b.div2 |= o.div2_small;
                    boosted = b;
                    &boosted
                } else {
                    o
                };
                let mut se = crate::search::Search::new(&ch, oo);
                let mut pick: Option<Found> = None;
                for &(_, t) in scr.iter().take(o.shortlist) {
                    let f = se.go(t, oo.depth, true);
                    if pick.as_ref().map_or(true, |p| f.cost < p.cost) {
                        pick = Some(f);
                    }
                }
                tm[2] += t0.elapsed().as_secs_f64();
                pick.expect("at least one uncovered target")
            }
            _ => {
                let s = Solver { ch: &ch, o };
                s.solve(unc[0], o.depth, true)
            }
        };
        if std::env::var_os("ARCH_TRACE").is_some() {
            let before = m.prog.len();
            m.run_plan(&ch, &chosen.plan);
            eprintln!("pool={} est={} real={} {} = {}", pool.len(), chosen.cost, m.prog.len() - before, chosen.plan.val(), fmt_plan(&ch, &chosen.plan));
            if std::env::var_os("ARCH_PROBE6").is_some() && pool.len() >= 40 && chosen.cost >= 7 {
                let r = exact_l3(&ch, &pool, chosen.plan.val(), chosen.cost - 1);
                eprintln!("  probe6: cheaper exact = {:?}", r);
            }
            continue;
        }
        m.run_plan(&ch, &chosen.plan);
    }
    if std::env::var_os("ARCH_TIME").is_some() {
        eprintln!("time build={:.2} screen={:.2} screen+full={:.2} steps={}", tm[0], tm[1], tm[2], steps);
    }
    m.prog
}

/// Probe only: cheapest cost <= `cap` of t = v op a where v = x op p (x cheap, p pool) and a cheap.
pub fn exact_l3(ch: &Cheap, pool: &[u64], t: u64, cap: u32) -> Option<u32> {
    let lim = ch.lim;
    let mut best: Option<u32> = None;
    for (&x, rec) in ch.map.iter() {
        let cx = rec.cost as u32;
        if cx == 0 || cx + 2 >= cap {
            continue;
        }
        for &p in pool {
            for op in 0..4u8 {
                for (a, b) in [(x, p), (p, x)] {
                    let Some(v) = apply(op, a, b, lim) else { continue };
                    let cv = cx + 1;
                    // t = v op' w with w cheap
                    let mut chk = |w: u64| {
                        if let Some(cw) = ch.cost(w) {
                            let c = cv + cw + 1;
                            if c <= cap && best.map_or(true, |b| c < b) {
                                best = Some(c);
                            }
                        }
                    };
                    if t > v { chk(t - v); }
                    if v > t { chk(v - t); }
                    chk(t.wrapping_add(v));
                    if v > 1 && t % v == 0 { chk(t / v); }
                    if t > 1 && v % t == 0 { chk(v / t); }
                }
            }
        }
    }
    best
}

/// Debug rendering of a plan: cheap leaves show their cost as v~c.
pub fn fmt_plan(ch: &Cheap, p: &Plan) -> String {
    match p {
        Plan::Leaf(v) => format!("{}~{}", v, ch.cost(*v).unwrap_or(99)),
        Plan::Op { op, l, r, .. } => format!("({} {} {})", fmt_plan(ch, l), OPS[*op as usize], fmt_plan(ch, r)),
    }
}
