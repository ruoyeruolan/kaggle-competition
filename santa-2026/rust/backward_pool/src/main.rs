//! Santa 2026 "Elf Calculator" solver, v2: shared pool + meet-in-the-middle backward search.
//!
//! Each round: the live register values form the pool P. A forward table F holds every value
//! reachable from P in <= 2 instructions (with parents). For each remaining target t we enumerate
//! backward inverses (t = x op y, x in P or level-1) and probe F, which gives exact minimum cost
//! for the shapes covered (all <= 4, most of 5). Cheapest target is built first (greedy), so built
//! targets and their intermediates join the pool. Targets with no cheap plan are reduced with
//! a near-neighbour decomposition t = f +- d (f in F), d solved recursively.
//!
//! Input (stdin): line 1 = value_limit, line 2 = start values, line 3 = targets.
//! Output (stdout): one instruction per line: "op i j d".

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::time::Instant;

const NREG: usize = 48;
const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
const DIV: u8 = 3;
const OPCH: [char; 4] = ['+', '-', '*', '/'];
const LEAF: u8 = 255;
const ENTRY_BYTES: usize = 8 + 24; // key + Ent
const LOAD_NUM: usize = 5; // max load factor 5/8
const LOAD_DEN: usize = 8;
const MAX_LEVEL: usize = 7;

#[inline]
fn apply(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    match op {
        ADD => {
            let v = a.checked_add(b)?;
            if v <= lim {
                Some(v)
            } else {
                None
            }
        }
        SUB => {
            if a > b {
                Some(a - b)
            } else {
                None
            }
        }
        MUL => {
            let v = (a as u128) * (b as u128);
            if v <= lim as u128 {
                Some(v as u64)
            } else {
                None
            }
        }
        _ => {
            if b != 0 && a % b == 0 {
                Some(a / b)
            } else {
                None
            }
        }
    }
}

/// All (y, op, x_is_left) with w = op(x, y) (x_is_left) or w = op(y, x). y != w, y >= 1.
#[inline]
fn inverses(w: u64, x: u64, lim: u64, out: &mut [(u64, u8, bool); 6]) -> usize {
    let mut n = 0;
    if w > x {
        out[n] = (w - x, ADD, true);
        n += 1;
    }
    if let Some(y) = w.checked_add(x) {
        if y <= lim {
            out[n] = (y, SUB, false); // w = y - x
            n += 1;
        }
    }
    if x > w {
        out[n] = (x - w, SUB, true); // w = x - y
        n += 1;
    }
    if x >= 2 {
        if w % x == 0 && w / x != w {
            out[n] = (w / x, MUL, true);
            n += 1;
        }
        let y = (w as u128) * (x as u128);
        if y <= lim as u128 {
            out[n] = (y as u64, DIV, false); // w = y / x
            n += 1;
        }
    }
    if w >= 2 && x % w == 0 && x / w != w {
        out[n] = (x / w, DIV, true); // w = x / y
        n += 1;
    }
    n
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------- forward table
#[derive(Clone, Copy, Default)]
struct Ent {
    a: u64,
    b: u64,
    op: u8,
    cost: u8,
}

struct Tab {
    keys: Vec<u64>,
    ents: Vec<Ent>,
    used: Vec<u32>,
    mask: usize,
    shift: u32,
    max_entries: usize,
    filter: Vec<u64>,
    fshift: u32,
}

impl Tab {
    /// Table sized from a byte budget (keys + entries + bloom filter).
    fn with_budget(bytes: usize) -> Self {
        let mut log2 = 12u32;
        while (1usize << (log2 + 1)) * (ENTRY_BYTES + 2) <= bytes && log2 < 28 {
            log2 += 1;
        }
        let slots = 1usize << log2;
        let flog2 = log2 + 3; // 8 filter bits per slot (1 byte)
        Tab {
            keys: vec![0; slots],
            ents: vec![Ent::default(); slots],
            used: Vec::with_capacity(slots * LOAD_NUM / LOAD_DEN),
            mask: slots - 1,
            shift: 64 - log2,
            max_entries: slots * LOAD_NUM / LOAD_DEN,
            filter: vec![0; 1 << (flog2 - 6)],
            fshift: 64 - flog2,
        }
    }
    fn clear(&mut self) {
        for &s in &self.used {
            self.keys[s as usize] = 0;
        }
        self.used.clear();
        self.filter.iter_mut().for_each(|f| *f = 0);
    }
    fn full(&self) -> bool {
        self.used.len() >= self.max_entries
    }
    #[inline]
    fn fbit(&self, k: u64) -> usize {
        (k.wrapping_mul(0xD6E8FEB86659FD93) >> self.fshift) as usize
    }
    #[inline]
    fn insert(&mut self, k: u64, e: Ent) -> bool {
        let mut s = (k.wrapping_mul(0x9E3779B97F4A7C15) >> self.shift) as usize;
        loop {
            let kk = self.keys[s];
            if kk == 0 {
                if self.full() {
                    return false;
                }
                self.keys[s] = k;
                self.ents[s] = e;
                self.used.push(s as u32);
                let b = self.fbit(k);
                self.filter[b >> 6] |= 1u64 << (b & 63);
                return true;
            }
            if kk == k {
                return false;
            }
            s = (s + 1) & self.mask;
        }
    }
    #[inline]
    fn get(&self, k: u64) -> Option<&Ent> {
        let b = self.fbit(k);
        if self.filter[b >> 6] >> (b & 63) & 1 == 0 {
            return None;
        }
        let mut s = (k.wrapping_mul(0x9E3779B97F4A7C15) >> self.shift) as usize;
        loop {
            let kk = self.keys[s];
            if kk == k {
                return Some(&self.ents[s]);
            }
            if kk == 0 {
                return None;
            }
            s = (s + 1) & self.mask;
        }
    }
    #[inline]
    fn cost(&self, k: u64) -> Option<u32> {
        self.get(k).map(|e| e.cost as u32)
    }
}

// ---------------------------------------------------------------- expressions
#[derive(Clone, Debug)]
enum Ex {
    V(u64),                   // value present in F (pool or table)
    Op(u8, Box<Ex>, Box<Ex>), // op(left, right)
}

fn mk(op: u8, x: Ex, y: Ex, x_left: bool) -> Ex {
    if x_left {
        Ex::Op(op, Box::new(x), Box::new(y))
    } else {
        Ex::Op(op, Box::new(y), Box::new(x))
    }
}

struct Engine {
    lim: u64,
    tab: Tab,
    lv: Vec<Vec<u64>>,
    complete: bool,
    kf: u32, // F is complete for all costs <= kf
    sorted: Vec<u64>,
    sorted_ok: bool,
    probes: u64,
    deep5_budget: u64,
    scale_bits: f64,
    refine: usize,
    mul_cap: usize,
    est_a: f64,
    est_b: f64,
    est_b_cur: f64,
    est_dyn: f64,
    partial: bool,
    window: usize,
    xlv: usize,
    f3: Vec<F3e>,
    f3_cap: usize,
    f3_w: u64,
    f3_iter: usize,
    pw_shift: u32,
    pw_iter: usize,
    look: usize,
    look_depth: u32,
    memo: HashMap<u64, Ex>,
    pw2: bool,
    l1_sorted: Vec<u64>,
    est_bits: u32,
    est_memo: HashMap<u64, f64>,
    refine_deep: usize,
    k5_bits: u32,
    k5_dmin: u32,
    k5_dmax: u32,
}

/// A cost-3 value outside F: v = op(a, b) with a, b in F.
#[derive(Clone, Copy)]
struct F3e {
    v: u64,
    a: u64,
    b: u64,
    op: u8,
}

impl Engine {
    /// Cost-3 values (L2 o L0, L1 o L1) in [lo, lim], sorted, capped at f3_cap entries.
    fn build_f3(&mut self, lo: u64) {
        self.f3.clear();
        let lim = self.lim;
        let cap = self.f3_cap;
        let mut push = |f3: &mut Vec<F3e>, tab: &Tab, v: u64, a: u64, b: u64, op: u8| {
            if v >= lo && f3.len() < cap && tab.get(v).is_none() {
                f3.push(F3e { v, a, b, op });
            }
        };
        let (l0, l1, l2) = (&self.lv[0], &self.lv[1], &self.lv[2]);
        for &x in l2.iter() {
            for &q in l0.iter() {
                for op in 0..4u8 {
                    if let Some(v) = apply(op, x, q, lim) {
                        push(&mut self.f3, &self.tab, v, x, q, op);
                    }
                    if op != ADD && op != MUL {
                        if let Some(v) = apply(op, q, x, lim) {
                            push(&mut self.f3, &self.tab, v, q, x, op);
                        }
                    }
                }
            }
        }
        for i in 0..l1.len() {
            let x = l1[i];
            for &y in &l1[i..] {
                for op in 0..4u8 {
                    if let Some(v) = apply(op, x, y, lim) {
                        push(&mut self.f3, &self.tab, v, x, y, op);
                    }
                    if op != ADD && op != MUL && x != y {
                        if let Some(v) = apply(op, y, x, lim) {
                            push(&mut self.f3, &self.tab, v, y, x, op);
                        }
                    }
                }
            }
        }
        self.f3.sort_unstable_by_key(|e| e.v);
        self.f3.dedup_by_key(|e| e.v);
    }

    /// t = a*b +- z with a in L0/L1, b in F (sorted window around t/a), z in F.
    fn prod_window(&mut self, t: u64, bound: u32) -> Option<(u32, Ex)> {
        if bound <= 4 {
            return None;
        }
        self.ensure_sorted();
        let w = self.f3_w.min(t >> self.pw_shift);
        let lim = self.lim;
        let mut best: Option<(u32, Ex)> = None;
        let mut bnd = bound;
        for lvl in 0..2usize {
            if lvl as u32 + 4 >= bnd {
                break;
            }
            for ai in 0..self.lv[lvl].len() {
                let a = self.lv[lvl][ai];
                if a < 2 {
                    continue;
                }
                let lo = t.saturating_sub(w) / a;
                let hi = (t.saturating_add(w) / a).min(lim / a);
                let mut k = self.sorted.partition_point(|&v| v < lo.max(2));
                let mut it = 0;
                while k < self.sorted.len() && self.sorted[k] <= hi && it < self.pw_iter {
                    let b = self.sorted[k];
                    k += 1;
                    it += 1;
                    let cb = self.tab.cost(b).unwrap_or(9);
                    if lvl as u32 + cb + 2 >= bnd {
                        continue;
                    }
                    let prod = a * b;
                    let pe = Ex::Op(MUL, Box::new(Ex::V(a)), Box::new(Ex::V(b)));
                    if prod == t {
                        let c = lvl as u32 + cb + 1;
                        if c < bnd {
                            bnd = c;
                            best = Some((c, pe));
                        }
                        continue;
                    }
                    let (z, op) = if prod < t { (t - prod, ADD) } else { (prod - t, SUB) };
                    self.probes += 1;
                    if let Some(cz) = self.tab.cost(z) {
                        let c = lvl as u32 + cb + cz + 2;
                        if c < bnd {
                            bnd = c;
                            best = Some((c, Ex::Op(op, Box::new(pe), Box::new(Ex::V(z)))));
                        }
                    }
                }
            }
        }
        // a in L2, b in L1 (sorted), z in F: cost 2 + 1 + cz + 2
        if self.pw2 && bnd > 6 {
            if self.l1_sorted.len() != self.lv[1].len() {
                self.l1_sorted = self.lv[1].clone();
                self.l1_sorted.sort_unstable();
            }
            let n1 = self.l1_sorted.len();
            for ai in 0..self.lv[2].len() {
                if bnd <= 6 {
                    break;
                }
                let a = self.lv[2][ai];
                if a < 2 {
                    continue;
                }
                let lo = t.saturating_sub(w) / a;
                let hi = (t.saturating_add(w) / a).min(lim / a);
                if hi < 2 || lo > self.l1_sorted[n1 - 1] {
                    continue;
                }
                let mut k = self.l1_sorted.partition_point(|&v| v < lo.max(2));
                while k < n1 && self.l1_sorted[k] <= hi {
                    let b = self.l1_sorted[k];
                    k += 1;
                    let prod = a * b;
                    let pe = Ex::Op(MUL, Box::new(Ex::V(a)), Box::new(Ex::V(b)));
                    if prod == t {
                        if 4 < bnd {
                            bnd = 4;
                            best = Some((4, pe));
                        }
                        continue;
                    }
                    let (z, op) = if prod < t { (t - prod, ADD) } else { (prod - t, SUB) };
                    self.probes += 1;
                    if let Some(cz) = self.tab.cost(z) {
                        let c = 2 + 1 + cz + 2;
                        if c < bnd {
                            bnd = c;
                            best = Some((c, Ex::Op(op, Box::new(pe), Box::new(Ex::V(z)))));
                        }
                    }
                }
            }
        }
        best
    }

    /// t = A +- z with A a cost-3 value near t and z in F.
    fn f3_window(&mut self, t: u64, bound: u32) -> Option<(u32, Ex)> {
        if self.f3.is_empty() || bound <= 4 {
            return None;
        }
        let lo = t.saturating_sub(self.f3_w);
        let hi = t.saturating_add(self.f3_w);
        let mut k = self.f3.partition_point(|e| e.v < lo);
        let mut best: Option<(u32, Ex)> = None;
        let mut bnd = bound;
        let mut it = 0;
        while k < self.f3.len() && self.f3[k].v <= hi && it < self.f3_iter {
            let e = self.f3[k];
            k += 1;
            it += 1;
            let ae = Ex::Op(e.op, Box::new(Ex::V(e.a)), Box::new(Ex::V(e.b)));
            if e.v == t {
                return Some((3, ae));
            }
            let (z, op) = if e.v < t { (t - e.v, ADD) } else { (e.v - t, SUB) };
            if let Some(cz) = self.probe(z) {
                let c = 3 + cz + 1;
                if c < bnd {
                    bnd = c;
                    best = Some((c, Ex::Op(op, Box::new(ae), Box::new(Ex::V(z)))));
                }
            }
        }
        best
    }

    fn build(&mut self, pool: &[u64]) {
        self.memo.clear();
        self.est_memo.clear();
        self.l1_sorted.clear();
        self.tab.clear();
        for l in self.lv.iter_mut() {
            l.clear();
        }
        self.sorted_ok = false;
        let lim = self.lim;
        let mut levels: Vec<Vec<u64>> = std::mem::take(&mut self.lv);
        levels.resize(MAX_LEVEL + 1, Vec::new());
        for &p in pool {
            if self.tab.insert(p, Ent { a: 0, b: 0, op: LEAF, cost: 0 }) {
                levels[0].push(p);
            }
        }
        self.complete = true;
        self.kf = 0;
        for k in 1..=MAX_LEVEL {
            // size estimate of level k: chain part + tree part
            let n0 = levels[0].len() + 1;
            let mut est = levels[k - 1].len() * n0 * 5;
            for i in 1..k {
                let j = k - 1 - i;
                if i <= j && j >= 1 {
                    est += levels[i].len() * levels[j].len() * 4;
                }
            }
            if k > 2 && self.tab.used.len() + est / 2 > self.tab.max_entries && !(self.partial && k == self.kf as usize + 1) {
                break;
            }
            let mut cur = std::mem::take(&mut levels[k]);
            let cost = k as u8;
            let mut full = false;
            // pairs (i, j) with i + j = k - 1, i <= j (pool self-pairs included at i = j = 0)
            'pairs: for i in 0..k {
                let j = k - 1 - i;
                if i > j {
                    break;
                }
                for xi in 0..levels[i].len() {
                    let x = levels[i][xi];
                    let y0 = if i == j { xi } else { 0 };
                    for yi in y0..levels[j].len() {
                        let y = levels[j][yi];
                        for op in 0..4u8 {
                            if let Some(v) = apply(op, x, y, lim) {
                                if self.tab.insert(v, Ent { a: x, b: y, op, cost }) {
                                    cur.push(v);
                                }
                            }
                            if x != y {
                                if let Some(v) = apply(op, y, x, lim) {
                                    if self.tab.insert(v, Ent { a: y, b: x, op, cost }) {
                                        cur.push(v);
                                    }
                                }
                            }
                        }
                    }
                    if self.tab.full() {
                        full = true;
                        break 'pairs;
                    }
                }
            }
            // self-application of level-(k-1) values (x o x) is a cost-k chain
            if !full && k >= 2 {
                for xi in 0..levels[k - 1].len() {
                    let x = levels[k - 1][xi];
                    for op in [ADD, MUL] {
                        if let Some(v) = apply(op, x, x, lim) {
                            if self.tab.insert(v, Ent { a: x, b: x, op, cost }) {
                                cur.push(v);
                            }
                        }
                    }
                }
            }
            levels[k] = cur;
            if full || self.tab.full() {
                self.complete = false;
                break;
            }
            self.kf = k as u32;
        }
        let mx = levels.iter().flat_map(|l| l.iter()).copied().max().unwrap_or(1);
        self.scale_bits = (64 - mx.leading_zeros()) as f64;
        // bits gained per instruction shrinks for small pools; scale the bit-length model
        let fbits = (self.tab.used.len().max(2) as f64).log2();
        let bpo = fbits / self.kf.max(1) as f64;
        self.est_b_cur = if self.est_dyn > 0.0 { (self.est_dyn * bpo).min(self.est_b) } else { self.est_b };
        self.lv = levels;
    }

    fn ensure_sorted(&mut self) {
        if self.sorted_ok {
            return;
        }
        self.sorted.clear();
        for l in &self.lv {
            self.sorted.extend_from_slice(l);
        }
        self.sorted.sort_unstable();
        self.sorted_ok = true;
    }

    #[inline]
    fn probe(&mut self, y: u64) -> Option<u32> {
        self.probes += 1;
        self.tab.cost(y)
    }

    /// Minimum-cost plan for t among the covered shapes, with cost <= kmax (kmax <= 5).
    fn search(&mut self, t: u64, kmax: u32, allow5: bool) -> Option<(u32, Ex)> {
        if let Some(c) = self.probe(t) {
            return if c <= kmax { Some((c, Ex::V(t))) } else { None };
        }
        let lim = self.lim;
        let mut best: Option<(u32, Ex)> = None;
        let mut bound = kmax + 1; // strict upper bound for improvement
        let mut inv = [(0u64, 0u8, false); 6];
        let mut inv2 = [(0u64, 0u8, false); 6];
        // t = x o y, x in L0 (cost 0) or L1 (cost 1); y in F
        for lvl in 0..self.xlv.min(self.lv.len()) {
            if lvl as u32 + 1 >= bound {
                break;
            }
            for xi in 0..self.lv[lvl].len() {
                let x = self.lv[lvl][xi];
                let n = inverses(t, x, lim, &mut inv);
                for &(y, op, xl) in &inv[..n] {
                    if let Some(cy) = self.probe(y) {
                        let c = lvl as u32 + cy + 1;
                        if c < bound {
                            bound = c;
                            best = Some((c, mk(op, Ex::V(x), Ex::V(y), xl)));
                        }
                    }
                }
            }
        }
        // chains through two pool values: t = p o b, b = p' o y
        if bound > 3 {
            let l0 = self.lv[0].clone();
            for &p in &l0 {
                let n = inverses(t, p, lim, &mut inv);
                for &(b, op, pl) in &inv[..n] {
                    for &q in &l0 {
                        let m = inverses(b, q, lim, &mut inv2);
                        for &(y, op2, ql) in &inv2[..m] {
                            if let Some(cy) = self.probe(y) {
                                let c = cy + 2;
                                if c < bound {
                                    bound = c;
                                    let inner = mk(op2, Ex::V(q), Ex::V(y), ql);
                                    best = Some((c, mk(op, Ex::V(p), inner, pl)));
                                }
                            }
                        }
                    }
                }
            }
        }
        if !allow5 || bound <= self.kf + 3 {
            return best;
        }
        // ---- cost 5 shapes (expensive) ----
        let budget_end = self.probes + self.deep5_budget;
        // (2,2): t = x o y, x in L2, y in L2
        for xi in 0..self.lv[2].len() {
            let x = self.lv[2][xi];
            let n = inverses(t, x, lim, &mut inv);
            for &(y, op, xl) in &inv[..n] {
                if let Some(cy) = self.probe(y) {
                    let c = cy + 3;
                    if c < bound {
                        return Some((c, mk(op, Ex::V(x), Ex::V(y), xl)));
                    }
                }
            }
        }
        // t = x o b (x in L1), b = p o y   and   t = p o b, b = x o y (x in L1)
        let l0 = self.lv[0].clone();
        for xi in 0..self.lv[1].len() {
            if self.probes > budget_end {
                return best;
            }
            let x = self.lv[1][xi];
            let n = inverses(t, x, lim, &mut inv);
            for &(b, op, xl) in &inv[..n] {
                for &p in &l0 {
                    let m = inverses(b, p, lim, &mut inv2);
                    for &(y, op2, pl) in &inv2[..m] {
                        if let Some(cy) = self.probe(y) {
                            if cy + 3 < bound {
                                let inner = mk(op2, Ex::V(p), Ex::V(y), pl);
                                return Some((cy + 3, mk(op, Ex::V(x), inner, xl)));
                            }
                        }
                    }
                }
            }
        }
        let l1 = self.lv[1].clone();
        for &p in &l0 {
            let n = inverses(t, p, lim, &mut inv);
            for &(b, op, pl) in &inv[..n] {
                if self.probes > budget_end {
                    return best;
                }
                for &x in &l1 {
                    let m = inverses(b, x, lim, &mut inv2);
                    for &(y, op2, xl) in &inv2[..m] {
                        if let Some(cy) = self.probe(y) {
                            if cy + 3 < bound {
                                let inner = mk(op2, Ex::V(x), Ex::V(y), xl);
                                return Some((cy + 3, mk(op, Ex::V(p), inner, pl)));
                            }
                        }
                    }
                }
            }
        }
        // three pool chain: t = p o b1, b1 = q o b2, b2 = r o y
        let mut inv3 = [(0u64, 0u8, false); 6];
        for &p in &l0 {
            let n = inverses(t, p, lim, &mut inv);
            for &(b1, op1, pl) in &inv[..n] {
                for &q in &l0 {
                    let m = inverses(b1, q, lim, &mut inv2);
                    for &(b2, op2, ql) in &inv2[..m] {
                        if self.probes > budget_end {
                            return best;
                        }
                        for &r in &l0 {
                            let k = inverses(b2, r, lim, &mut inv3);
                            for &(y, op3, rl) in &inv3[..k] {
                                if let Some(cy) = self.probe(y) {
                                    if cy + 3 < bound {
                                        let e3 = mk(op3, Ex::V(r), Ex::V(y), rl);
                                        let e2 = mk(op2, Ex::V(q), e3, ql);
                                        return Some((cy + 3, mk(op1, Ex::V(p), e2, pl)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    }

    /// Heuristic cost of a value: exact F cost, else a bit-length estimate.
    fn est_h(&self, v: u64) -> f64 {
        if let Some(c) = self.tab.cost(v) {
            return c as f64;
        }
        let bits = (64 - v.leading_zeros()) as f64;
        ((self.kf + 1) as f64).max(self.est_a + bits / self.est_b_cur)
    }

    /// Refined cost of a value: cheap exact search, else heuristic.
    fn est(&mut self, v: u64) -> f64 {
        if let Some(c) = self.tab.cost(v) {
            return c as f64;
        }
        if 64 - v.leading_zeros() > self.est_bits {
            return self.est_h(v).max((self.kf + 3) as f64);
        }
        if let Some(&c) = self.est_memo.get(&v) {
            return c;
        }
        let c = match self.search(v, self.kf + 2, false) {
            Some((c, _)) => c as f64,
            None => self.est_h(v).max((self.kf + 3) as f64),
        };
        self.est_memo.insert(v, c);
        c
    }

    /// Plan for t: exact search, else reduction t = f +- d or t = x*q +- r (recursive).
    fn deep(&mut self, t: u64, depth: u32, k5: bool) -> Ex {
        let k5_here = k5 && 64 - t.leading_zeros() <= self.k5_bits && depth >= self.k5_dmin && depth <= self.k5_dmax;
        let kmax = if k5_here { self.kf.max(2) + 3 } else { self.kf + 3 };
        if let Some((_, e)) = self.search(t, kmax, k5_here) {
            return e;
        }
        self.ensure_sorted();
        // candidate: (heuristic score, kind, a, b, c)
        // kind 0: t = a + b; 1: t = a - b; 2: t = a*b + c; 3: t = a*b - c
        let mut cands: Vec<(f64, u8, u64, u64, u64)> = Vec::new();
        let pos = self.sorted.partition_point(|&v| v < t);
        let lo = pos.saturating_sub(16);
        let hi = (pos + 16).min(self.sorted.len());
        for k in lo..hi {
            let f = self.sorted[k];
            if f == t {
                continue;
            }
            let (d, kind) = if f < t { (t - f, 0u8) } else { (f - t, 1u8) };
            if d >= t {
                continue;
            }
            let sc = self.est_h(f) + 1.0 + self.est_h(d);
            cands.push((sc, kind, f, d, 0));
        }
        let lim = self.lim;
        const MARGIN: f64 = 2.0;
        let mut thr = cands.iter().map(|c| c.0).fold(f64::INFINITY, f64::min) + MARGIN;
        for lvl in 0..self.lv.len() {
            if self.lv[lvl].len() > self.mul_cap {
                continue;
            }
            for xi in 0..self.lv[lvl].len() {
                let x = self.lv[lvl][xi];
                if x < 2 || x >= t {
                    continue;
                }
                let q = t / x;
                let r = t % x;
                if q < 2 {
                    continue;
                }
                let cx = lvl as f64;
                if cx + 2.0 >= thr {
                    break;
                }
                if r == 0 {
                    let sc = cx + 1.0 + self.est_h(q);
                    if sc < thr {
                        cands.push((sc, 2, x, q, 0));
                        thr = thr.min(sc + MARGIN);
                    }
                    continue;
                }
                let sc = cx + 2.0 + self.est_h(q) + self.est_h(r);
                if sc < thr {
                    cands.push((sc, 2, x, q, r));
                    thr = thr.min(sc + MARGIN);
                }
                if apply(MUL, x, q + 1, lim).is_some() {
                    let r2 = x * (q + 1) - t;
                    let sc = cx + 2.0 + self.est_h(q + 1) + self.est_h(r2);
                    if sc < thr {
                        cands.push((sc, 3, x, q + 1, r2));
                        thr = thr.min(sc + MARGIN);
                    }
                }
            }
        }
        // window products: t = a*b +- c with a, b in F, b nearest to t/a
        if self.window > 0 {
            let ns = self.sorted.len();
            let mut thr = cands.iter().map(|c| c.0).fold(f64::INFINITY, f64::min) + 1.5;
            for ai in 0..ns {
                let a = self.sorted[ai];
                if a < 2 {
                    continue;
                }
                let q = t / a;
                if q < a {
                    break;
                }
                let ca = self.tab.cost(a).unwrap_or(0) as f64;
                if ca + 2.0 >= thr {
                    continue;
                }
                let pos = self.sorted.partition_point(|&v| v < q);
                let lo = pos.saturating_sub(self.window);
                let hi = (pos + self.window).min(ns);
                for bi in lo..hi {
                    let b = self.sorted[bi];
                    if b < 2 {
                        continue;
                    }
                    let prod = a as u128 * b as u128;
                    if prod > lim as u128 {
                        continue;
                    }
                    let prod = prod as u64;
                    let cb = self.tab.cost(b).unwrap_or(0) as f64;
                    let (kind, c) = if prod <= t { (2u8, t - prod) } else { (3u8, prod - t) };
                    let sc = ca + cb + 1.0 + if c == 0 { 0.0 } else { 1.0 + self.est_h(c) };
                    if sc < thr {
                        thr = thr.min(sc + 1.5);
                        cands.push((sc, kind, a, b, c));
                    }
                }
            }
        }
        assert!(!cands.is_empty(), "no decomposition for {t}");
        cands.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("nan"));
        cands.truncate(if depth == 0 { self.refine } else { self.refine_deep });
        let mut scored: Vec<(f64, usize)> = Vec::with_capacity(cands.len());
        for ci in 0..cands.len() {
            let (_, kind, a, b, c) = cands[ci];
            let sc = match kind {
                0 | 1 => self.est(a) + 1.0 + self.est(b),
                _ => {
                    let rc = if c == 0 { 0.0 } else { 1.0 + self.est(c) };
                    self.est(a) + 1.0 + self.est(b) + rc
                }
            };
            scored.push((sc, ci));
        }
        scored.sort_by(|x, y| x.0.partial_cmp(&y.0).expect("nan"));
        let look = if depth < self.look_depth { self.look.max(1) } else { 1 };
        let mut best: Option<(usize, Ex)> = None;
        for &(_, ci) in scored.iter().take(look) {
            let (_, kind, a, b, c) = cands[ci];
            let e = self.build_cand(kind, a, b, c, depth, k5);
            let n = if look > 1 { self.count_new(&e) } else { 0 };
            if best.as_ref().map_or(true, |bb| n < bb.0) {
                best = Some((n, e));
            }
        }
        best.expect("candidate").1
    }

    fn sub_plan(&mut self, v: u64, depth: u32, k5: bool) -> Ex {
        if self.tab.get(v).is_some() {
            return Ex::V(v);
        }
        if let Some(e) = self.memo.get(&v) {
            return e.clone();
        }
        let e = self.deep(v, depth + 1, k5);
        self.memo.insert(v, e.clone());
        e
    }

    fn build_cand(&mut self, kind: u8, a: u64, b: u64, c: u64, depth: u32, k5: bool) -> Ex {
        match kind {
            0 => Ex::Op(ADD, Box::new(self.sub_plan(a, depth, k5)), Box::new(self.sub_plan(b, depth, k5))),
            1 => Ex::Op(SUB, Box::new(self.sub_plan(a, depth, k5)), Box::new(self.sub_plan(b, depth, k5))),
            _ => {
                let prod = Ex::Op(MUL, Box::new(self.sub_plan(a, depth, k5)), Box::new(self.sub_plan(b, depth, k5)));
                if c == 0 {
                    prod
                } else {
                    let op = if kind == 2 { ADD } else { SUB };
                    Ex::Op(op, Box::new(prod), Box::new(self.sub_plan(c, depth, k5)))
                }
            }
        }
    }

    /// Number of distinct new (non-pool) values an expression creates.
    fn count_new(&self, e: &Ex) -> usize {
        fn walk(eng: &Engine, e: &Ex, seen: &mut Vec<u64>) -> u64 {
            match e {
                Ex::V(v) => {
                    let ent = *eng.tab.get(*v).expect("value not in table");
                    if ent.op != LEAF && !seen.contains(v) {
                        walk(eng, &Ex::V(ent.a), seen);
                        walk(eng, &Ex::V(ent.b), seen);
                        seen.push(*v);
                    }
                    *v
                }
                Ex::Op(op, l, r) => {
                    let a = walk(eng, l, seen);
                    let b = walk(eng, r, seen);
                    let v = apply(*op, a, b, eng.lim).expect("bad expr");
                    let in_pool = eng.tab.get(v).map_or(false, |x| x.op == LEAF);
                    if !in_pool && !seen.contains(&v) {
                        seen.push(v);
                    }
                    v
                }
            }
        }
        let mut seen = Vec::new();
        walk(self, e, &mut seen);
        seen.len()
    }

    fn eval(&self, e: &Ex) -> u64 {
        match e {
            Ex::V(v) => *v,
            Ex::Op(op, l, r) => apply(*op, self.eval(l), self.eval(r), self.lim).expect("bad expr"),
        }
    }

    /// Flatten into steps (op, a, b, v) skipping values already in the pool or emitted.
    fn flatten(&self, e: &Ex, pool: &HashMap<u64, usize>, steps: &mut Vec<(u8, u64, u64, u64)>) -> u64 {
        match e {
            Ex::V(v) => {
                if pool.contains_key(v) || steps.iter().any(|s| s.3 == *v) {
                    return *v;
                }
                let ent = *self.tab.get(*v).expect("value not in table");
                assert!(ent.op != LEAF, "leaf not in pool");
                let a = self.flatten(&Ex::V(ent.a), pool, steps);
                let b = self.flatten(&Ex::V(ent.b), pool, steps);
                if !steps.iter().any(|s| s.3 == *v) {
                    steps.push((ent.op, a, b, *v));
                }
                *v
            }
            Ex::Op(op, l, r) => {
                let a = self.flatten(l, pool, steps);
                let b = self.flatten(r, pool, steps);
                let v = apply(*op, a, b, self.lim).expect("bad expr in flatten");
                if !pool.contains_key(&v) && !steps.iter().any(|s| s.3 == v) {
                    steps.push((*op, a, b, v));
                }
                v
            }
        }
    }
}

// ---------------------------------------------------------------- machine / register allocation
#[derive(Clone)]
struct Machine {
    regs: [u64; NREG], // 0 = undefined
    last: [u64; NREG],
    sticky: [bool; NREG],
    clock: u64,
    prog: Vec<(u8, u8, u8, u8)>,
    where_: HashMap<u64, usize>,
}

impl Machine {
    fn new(start: &[u64]) -> Self {
        let mut m = Machine {
            regs: [0; NREG],
            last: [0; NREG],
            sticky: [false; NREG],
            clock: 0,
            prog: vec![],
            where_: HashMap::new(),
        };
        for (i, &v) in start.iter().enumerate() {
            m.regs[i] = v;
            m.sticky[i] = true;
            m.where_.entry(v).or_insert(i);
        }
        m
    }
    fn pool(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.where_.keys().copied().collect();
        out.sort_unstable();
        out
    }
    fn exec_steps(&mut self, steps: &[(u8, u64, u64, u64)], keep: &dyn Fn(u64) -> u8) {
        for (k, &(op, a, b, v)) in steps.iter().enumerate() {
            let i = *self.where_.get(&a).expect("operand a missing");
            let j = *self.where_.get(&b).expect("operand b missing");
            let mut d = usize::MAX;
            for r in 0..NREG {
                if self.regs[r] == 0 {
                    d = r;
                    break;
                }
            }
            if d == usize::MAX {
                let mut best = (u8::MAX, u64::MAX);
                for r in 0..NREG {
                    if self.sticky[r] {
                        continue;
                    }
                    let rv = self.regs[r];
                    if steps[k + 1..].iter().any(|s| s.1 == rv || s.2 == rv) {
                        continue;
                    }
                    let pri = keep(rv);
                    if (pri, self.last[r]) < best {
                        best = (pri, self.last[r]);
                        d = r;
                    }
                }
                assert!(d != usize::MAX, "no register to evict");
            }
            self.clock += 1;
            self.last[i] = self.clock;
            self.last[j] = self.clock;
            let old = self.regs[d];
            if old != 0 && self.where_.get(&old) == Some(&d) {
                self.where_.remove(&old);
            }
            self.regs[d] = v;
            self.sticky[d] = false;
            self.last[d] = self.clock;
            self.where_.insert(v, d);
            self.prog.push((op, i as u8, j as u8, d as u8));
        }
    }
}

/// Remove instructions whose result is never read and that cover no new target.
fn dead_code_elim(prog: &[(u8, u8, u8, u8)], start: &[u64], targets: &[u64], lim: u64) -> Vec<(u8, u8, u8, u8)> {
    let mut cur: Vec<(u8, u8, u8, u8)> = prog.to_vec();
    loop {
        // forward simulate to find values and first coverage
        let mut regs = [0u64; NREG];
        for (i, &v) in start.iter().enumerate() {
            regs[i] = v;
        }
        let mut covered: std::collections::HashSet<u64> = start.iter().copied().collect();
        let tset: std::collections::HashSet<u64> = targets.iter().copied().collect();
        let mut needed = vec![false; cur.len()];
        for (k, &(op, i, j, d)) in cur.iter().enumerate() {
            let v = apply(op, regs[i as usize], regs[j as usize], lim).expect("invalid program");
            regs[d as usize] = v;
            if tset.contains(&v) && covered.insert(v) {
                needed[k] = true;
            }
        }
        // backward liveness on registers
        let mut live = [false; NREG];
        for k in (0..cur.len()).rev() {
            let (_, i, j, d) = cur[k];
            let need = needed[k] || live[d as usize];
            live[d as usize] = false;
            if need {
                needed[k] = true;
                live[i as usize] = true;
                live[j as usize] = true;
            }
        }
        let next: Vec<_> = cur.iter().zip(&needed).filter(|(_, &n)| n).map(|(s, _)| *s).collect();
        if next.len() == cur.len() {
            return next;
        }
        cur = next;
    }
}

#[derive(Clone)]
struct Params {
    mem_mb: usize,
    time_limit: f64,
    seed: u64,
    restarts: usize,
    k5_cands: usize,
    deep5_budget: u64,
    noise: f64,
    refine: usize,
    mul_cap: usize,
    est_a: f64,
    est_b: f64,
    partial: bool,
    fmax: usize,
    calib: usize,
    window: usize,
    xlv: usize,
    evict: u8,
    basis: usize,
    basis_lo: u32,
    basis_hi: f64,
    f3: bool,
    f3_cap: usize,
    f3_wbits: u32,
    f3_iter: usize,
    pw: bool,
    pw_shift: u32,
    pw_iter: usize,
    pw_every: usize,
    pw_bound: u32,
    est_dyn: f64,
    look: usize,
    look_depth: u32,
    lam: f64,
    tie: bool,
    mu: f64,
    pw2: bool,
    diverse: bool,
    est_bits: u32,
    refine_deep: usize,
    deep_k5: bool,
    k5_bits: u32,
    k5_dmin: u32,
    k5_dmax: u32,
    verbose: bool,
}

/// Debug: actual plan cost by bit length for random values at the current pool.
fn calibrate(eng: &mut Engine, m: &Machine, rng: &mut Rng) {
    eprintln!("calib pool={} kf={} F={}", m.where_.len(), eng.kf, eng.tab.used.len());
    for (k, l) in eng.lv.iter().enumerate() {
        let mut h = [0usize; 13];
        for &v in l {
            h[((64 - v.leading_zeros()) / 5) as usize] += 1;
        }
        eprintln!("level {k} n={} by5bits={:?}", l.len(), h);
    }
    let mut pb: Vec<u32> = m.where_.keys().map(|v| 64 - v.leading_zeros()).collect();
    pb.sort();
    eprintln!("pool bits {:?}", pb);
    for bits in (8..=60).step_by(4) {
        if bits > 64 - eng.lim.leading_zeros() {
            break;
        }
        let (mut sc, mut sd, mut nc, n) = (0u32, 0usize, 0u32, 60);
        for _ in 0..n {
            let v = (rng.next() >> (64 - bits)) | (1u64 << (bits - 1));
            if v > eng.lim {
                continue;
            }
            if let Some((c, _)) = eng.search(v, eng.kf + 2, false) {
                sc += c;
                nc += 1;
            }
            let e = eng.deep(v, 0, false);
            let mut steps = vec![];
            eng.flatten(&e, &m.where_, &mut steps);
            sd += steps.len();
        }
        eprintln!("bits {:2} cheap_found {:2}/{} avg_cheap {:.2} avg_deep {:.2}", bits, nc, n, sc as f64 / nc.max(1) as f64, sd as f64 / n as f64);
    }
}

type Steps = Vec<(u8, u64, u64, u64)>;

/// A cached plan is usable when every operand is in the pool or produced earlier in the plan.
/// Returns the plan restricted to steps whose result is not already in the pool.
fn revalidate(steps: &Steps, pool: &HashMap<u64, usize>) -> Option<Steps> {
    let mut out: Steps = Vec::with_capacity(steps.len());
    for &(op, a, b, v) in steps {
        let have = |x: u64, out: &Steps| pool.contains_key(&x) || out.iter().any(|s| s.3 == x);
        if !have(a, &out) || !have(b, &out) {
            return None;
        }
        if !pool.contains_key(&v) {
            out.push((op, a, b, v));
        }
    }
    Some(out)
}

fn eviction_priority(ev: u8, x: u64, lim: u64, tset: &[u64]) -> u8 {
    let sq = (lim as f64).sqrt() as u64;
    let size_tier = if x > lim / 2 { 0 } else if x > sq { 1 } else { 2 };
    let is_t = tset.binary_search(&x).is_ok();
    match ev {
        1 => u8::from(!is_t),
        2 => 0,
        3 => if is_t { 0 } else { 1 + size_tier },
        4 => x.leading_zeros() as u8,
        7 => (x.leading_zeros() / 2) as u8,
        8 => (x.leading_zeros() / 4) as u8,
        _ => size_tier,
    }
}

fn solve_once(start: &[u64], targets: &[u64], p: &Params, rng: &mut Rng, eng: &mut Engine, randomize: bool) -> Vec<(u8, u8, u8, u8)> {
    let mut m = Machine::new(start);
    let mut remaining: Vec<u64> = targets.iter().copied().filter(|t| !start.contains(t)).collect();
    remaining.sort_unstable();
    remaining.dedup();
    let mut tset: Vec<u64> = targets.to_vec();
    tset.sort_unstable();
    let lim = eng.lim;
    let mut round = 0usize;
    // per-target cached product-window plan: (round searched, steps)
    let mut cache: HashMap<u64, (usize, Steps)> = HashMap::new();
    while !remaining.is_empty() {
        let pool = m.pool();
        eng.build(&pool);
        let noise = |rng: &mut Rng| if randomize { rng.unit() * p.noise } else { 0.0 };
        let mut best: Option<(f64, u64, Steps)> = None;
        let half_bits = (64 - lim.leading_zeros()) / 2;
        let (lam, tie, mu) = (p.lam, p.tie, p.mu);
        let mut consider = |best: &mut Option<(f64, u64, Steps)>, key: f64, t: u64, steps: Steps| {
            let useful = steps.iter().filter(|s| 64 - s.3.leading_zeros() <= half_bits).count() as f64;
            let key = key - lam * useful - mu * (64 - t.leading_zeros()) as f64 / (2 * half_bits) as f64;
            let better = best.as_ref().map_or(true, |b| if tie { key <= b.0 } else { key < b.0 });
            if better {
                *best = Some((key, t, steps));
            }
        };
        let pr0 = eng.probes;
        for &t in &remaining {
            if let Some((_, e)) = eng.search(t, eng.kf + 2, false) {
                let mut steps = vec![];
                eng.flatten(&e, &m.where_, &mut steps);
                let key = steps.len() as f64 + noise(rng);
                consider(&mut best, key, t, steps);
            }
        }
        let pr1 = eng.probes;
        if p.pw && best.as_ref().map_or(true, |b| b.0 > 4.5) {
            for &t in &remaining {
                let bound = best.as_ref().map_or(8, |b| b.0.ceil() as u32 + 1);
                let cached = cache.get(&t).and_then(|(r, s)| if round - r < p.pw_every { revalidate(s, &m.where_) } else { None });
                let steps = match cached {
                    Some(s) => Some(s),
                    None => {
                        let found = eng.prod_window(t, bound.max(p.pw_bound)).map(|(_, e)| {
                            let mut steps = vec![];
                            eng.flatten(&e, &m.where_, &mut steps);
                            steps
                        });
                        match found {
                            Some(s) => {
                                cache.insert(t, (round, s.clone()));
                                Some(s)
                            }
                            None => {
                                cache.remove(&t);
                                None
                            }
                        }
                    }
                };
                if let Some(s) = steps {
                    let key = s.len() as f64 + noise(rng);
                    consider(&mut best, key, t, s);
                }
            }
        }
        let pr2 = eng.probes;
        let best_c = best.as_ref().map(|b| b.0);
        let src = if best.is_some() { "cheap/pw" } else { "deep" };
        let (t, steps) = match best {
            Some((_, t, s)) => (t, s),
            None => {
                let mut chosen: Option<(u64, Ex)> = None;
                for &t in remaining.iter().take(p.k5_cands) {
                    if let Some((_, e)) = eng.search(t, eng.kf.max(2) + 3, true) {
                        chosen = Some((t, e));
                        break;
                    }
                }
                let (t, e) = match chosen {
                    Some(c) => c,
                    None => {
                        let t = remaining[0];
                        (t, eng.deep(t, 0, p.deep_k5))
                    }
                };
                let mut steps = vec![];
                let v = eng.flatten(&e, &m.where_, &mut steps);
                assert_eq!(v, t, "expression does not evaluate to target");
                (t, steps)
            }
        };
        if p.verbose {
            eprintln!("probes cheap={} pw={} deep={}", pr1 - pr0, pr2 - pr1, eng.probes - pr2);
        }
        if p.calib > 0 && round == p.calib {
            calibrate(eng, &m, rng);
            std::process::exit(0);
        }
        round += 1;
        if p.verbose {
            eprintln!("pool={} kf={} F={} t={} ({} bits) steps={} best={:?} src={}", pool.len(), eng.kf, eng.tab.used.len(), t, 64 - t.leading_zeros(), steps.len(), best_c, src);
        }
        assert!(steps.last().map_or(false, |s| s.3 == t) || m.where_.contains_key(&t), "plan does not end at target");
        let tset = &tset;
        let ev = p.evict;
        m.exec_steps(&steps, &|x| eviction_priority(ev, x, lim, tset));
        let produced: Vec<u64> = steps.iter().map(|s| s.3).collect();
        remaining.retain(|x| !produced.contains(x));
    }
    m.prog
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut p = Params { mem_mb: 64, time_limit: 2.2, seed: 1, restarts: 8, k5_cands: 0, deep5_budget: 40_000_000, noise: 0.6, refine: 6, mul_cap: 2_000_000, est_a: 1.0, est_b: 6.5, partial: false, fmax: 0, calib: 0, window: 0, xlv: 2, evict: 8, basis: 0, basis_lo: 6, basis_hi: 0.5, f3: false, f3_cap: 4_000_000, f3_wbits: 32, f3_iter: 200_000, pw: true, pw_shift: 8, pw_iter: 3000, pw_every: 4, pw_bound: 8, est_dyn: 0.7, look: 6, look_depth: 2, lam: 0.0, tie: true, mu: 1.0, pw2: false, diverse: true, est_bits: 64, refine_deep: 6, deep_k5: false, k5_bits: 64, k5_dmin: 0, k5_dmax: 99, verbose: false };
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--mem" => p.mem_mb = v.parse().expect("--mem"),
            "--time" => p.time_limit = v.parse().expect("--time"),
            "--seed" => p.seed = v.parse().expect("--seed"),
            "--restarts" => p.restarts = v.parse().expect("--restarts"),
            "--k5" => p.k5_cands = v.parse().expect("--k5"),
            "--d5" => p.deep5_budget = v.parse().expect("--d5"),
            "--noise" => p.noise = v.parse().expect("--noise"),
            "--refine" => p.refine = v.parse().expect("--refine"),
            "--verbose" => p.verbose = v == "1",
            "--mulcap" => p.mul_cap = v.parse().expect("--mulcap"),
            "--esta" => p.est_a = v.parse().expect("--esta"),
            "--estb" => p.est_b = v.parse().expect("--estb"),
            "--partial" => p.partial = v == "1",
            "--fmax" => p.fmax = v.parse().expect("--fmax"),
            "--calib" => p.calib = v.parse().expect("--calib"),
            "--window" => p.window = v.parse().expect("--window"),
            "--xlv" => p.xlv = v.parse().expect("--xlv"),
            "--evict" => p.evict = v.parse().expect("--evict"),
            "--basis" => p.basis = v.parse().expect("--basis"),
            "--blo" => p.basis_lo = v.parse().expect("--blo"),
            "--bhi" => p.basis_hi = v.parse().expect("--bhi"),
            "--f3" => p.f3 = v == "1",
            "--pw" => p.pw = v == "1",
            "--pwshift" => p.pw_shift = v.parse().expect("--pwshift"),
            "--pwiter" => p.pw_iter = v.parse().expect("--pwiter"),
            "--pwevery" => p.pw_every = v.parse().expect("--pwevery"),
            "--pwbound" => p.pw_bound = v.parse().expect("--pwbound"),
            "--estdyn" => p.est_dyn = v.parse().expect("--estdyn"),
            "--look" => p.look = v.parse().expect("--look"),
            "--lam" => p.lam = v.parse().expect("--lam"),
            "--tie" => p.tie = v == "1",
            "--mu" => p.mu = v.parse().expect("--mu"),
            "--pw2" => p.pw2 = v == "1",
            "--diverse" => p.diverse = v == "1",
            "--estbits" => p.est_bits = v.parse().expect("--estbits"),
            "--refined" => p.refine_deep = v.parse().expect("--refined"),
            "--deepk5" => p.deep_k5 = v == "1",
            "--k5bits" => p.k5_bits = v.parse().expect("--k5bits"),
            "--k5dmin" => p.k5_dmin = v.parse().expect("--k5dmin"),
            "--k5dmax" => p.k5_dmax = v.parse().expect("--k5dmax"),
            "--lookd" => p.look_depth = v.parse().expect("--lookd"),
            "--f3cap" => p.f3_cap = v.parse().expect("--f3cap"),
            "--f3w" => p.f3_wbits = v.parse().expect("--f3w"),
            "--f3iter" => p.f3_iter = v.parse().expect("--f3iter"),
            _ => {
                eprintln!("unknown arg {}", args[i]);
                std::process::exit(2);
            }
        }
        i += 2;
    }
    let mut inp = String::new();
    io::stdin().read_to_string(&mut inp).expect("stdin");
    let mut lines = inp.lines();
    let lim: u64 = lines.next().expect("limit").trim().parse().expect("limit");
    let start: Vec<u64> = lines.next().expect("start").split_whitespace().map(|x| x.parse().expect("start")).collect();
    let targets: Vec<u64> = lines.next().expect("targets").split_whitespace().map(|x| x.parse().expect("target")).collect();
    let t0 = Instant::now();
    let mut rng = Rng(p.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut eng = Engine {
        lim,
        tab: {
            let mut t = Tab::with_budget(p.mem_mb << 20);
            if p.fmax > 0 {
                t.max_entries = t.max_entries.min(p.fmax);
            }
            t
        },
        lv: vec![Vec::new(); MAX_LEVEL + 1],
        complete: true,
        kf: 0,
        sorted: vec![],
        sorted_ok: false,
        probes: 0,
        deep5_budget: p.deep5_budget,
        scale_bits: 0.0,
        refine: p.refine,
        mul_cap: p.mul_cap,
        est_a: p.est_a,
        est_b: p.est_b,
        est_b_cur: p.est_b,
        est_dyn: p.est_dyn,
        partial: p.partial,
        window: p.window,
        xlv: p.xlv,
        f3: Vec::new(),
        f3_cap: p.f3_cap,
        f3_w: 1u64 << p.f3_wbits,
        f3_iter: p.f3_iter,
        pw_shift: p.pw_shift,
        pw_iter: p.pw_iter,
        look: p.look,
        look_depth: p.look_depth,
        memo: HashMap::new(),
        pw2: p.pw2,
        l1_sorted: Vec::new(),
        est_bits: p.est_bits,
        est_memo: HashMap::new(),
        refine_deep: p.refine_deep,
        k5_bits: p.k5_bits,
        k5_dmin: p.k5_dmin,
        k5_dmax: p.k5_dmax,
    };
    let mut best = dead_code_elim(&solve_once(&start, &targets, &p, &mut rng, &mut eng, false), &start, &targets, lim);
    let mut runs = 1;
    while runs < p.restarts && t0.elapsed().as_secs_f64() < p.time_limit {
        let mut pk = p.clone();
        if p.diverse {
            match runs % 4 {
                1 => pk.evict = 4,
                2 => pk.est_dyn = p.est_dyn - 0.1,
                3 => {
                    pk.est_dyn = p.est_dyn + 0.1;
                    pk.evict = 7;
                }
                _ => {}
            }
        }
        eng.est_dyn = pk.est_dyn;
        let prog = dead_code_elim(&solve_once(&start, &targets, &pk, &mut rng, &mut eng, true), &start, &targets, lim);
        if prog.len() < best.len() {
            best = prog;
        }
        runs += 1;
    }
    let out = io::stdout();
    let mut o = out.lock();
    for (op, a, b, d) in &best {
        writeln!(o, "{} {} {} {}", OPCH[*op as usize], a, b, d).expect("stdout");
    }
    eprintln!("ops={} runs={} secs={:.2} probes={} complete={}", best.len(), runs, t0.elapsed().as_secs_f64(), eng.probes, eng.complete);
}
