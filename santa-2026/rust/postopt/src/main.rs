//! Program post-optimizer for Santa 2026 "The Elf Calculator".
//!
//! Reads puzzles + an existing valid program on stdin (simple text format, see `read_input`),
//! turns each program into a value-level DAG, shrinks the DAG by local re-synthesis
//! (re-deriving a value with 1..3 new instructions from the other live values, found by
//! hash lookups / meet-in-the-middle), then re-emits it with register allocation
//! (furthest-next-use eviction with rematerialization). Every emitted program is checked
//! by an internal simulator; the caller (python) validates again and keeps the input
//! program whenever the result is not strictly better.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, BufWriter, Read, Write};
use std::time::Instant;

const N_REG: usize = 48;
const MAX_INSTR: usize = 4096;
const OP_ADD: u8 = 0;
const OP_SUB: u8 = 1;
const OP_MUL: u8 = 2;
const OP_DIV: u8 = 3;
const OP_START: u8 = 255;
const OP_CHARS: [char; 4] = ['+', '-', '*', '/'];
/// Max candidate rewrites evaluated per value per visit.
const CAND_CAP: usize = 96;
/// Rebuild the pair table after this many accepted moves even if no node was created.
const PAIR_REBUILD_EVERY: usize = 16;
/// Hard cap on pair-table entries (~40 bytes each incl. hash head) so one process stays well under
/// its share of the 4 GB budget (4 procs): 4M entries ~ 160 MB. Past the cap pairs are skipped.
const MAX_PAIR_ENTRIES: usize = 4_000_000;

/// Read a tuning override from the environment (for experiments); falls back to `default`.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name} must be an integer, got {v:?}")),
        Err(_) => default,
    }
}

// ---------------------------------------------------------------- hashing
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15) ^ self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

// ---------------------------------------------------------------- rng
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[inline]
fn calc(op: u8, a: u64, b: u64, limit: u64) -> Option<u64> {
    let v = match op {
        OP_ADD => a.checked_add(b)?,
        OP_SUB => {
            if a <= b {
                return None;
            }
            a - b
        }
        OP_MUL => {
            let p = (a as u128) * (b as u128);
            if p > limit as u128 {
                return None;
            }
            p as u64
        }
        OP_DIV => {
            if b == 0 || a % b != 0 {
                return None;
            }
            a / b
        }
        _ => return None,
    };
    if v == 0 || v > limit {
        None
    } else {
        Some(v)
    }
}

/// All (w, op, w_is_left) such that `x == w op c` (w left) or `x == c op w` (w right).
#[inline]
fn inverses(x: u64, c: u64, limit: u64, out: &mut Vec<(u64, u8, bool)>) {
    out.clear();
    if x > c {
        out.push((x - c, OP_ADD, true)); // x = w + c
    }
    if let Some(w) = x.checked_add(c) {
        if w <= limit {
            out.push((w, OP_SUB, true)); // x = w - c
        }
    }
    if c > x {
        out.push((c - x, OP_SUB, false)); // x = c - w
    }
    if c > 1 && x % c == 0 {
        out.push((x / c, OP_MUL, true)); // x = w * c
    }
    if c > 1 {
        let p = (x as u128) * (c as u128);
        if p <= limit as u128 {
            out.push((p as u64, OP_DIV, true)); // x = w / c
        }
    }
    if c > x && c % x == 0 {
        out.push((c / x, OP_DIV, false)); // x = c / w
    }
}

fn isqrt(x: u64) -> u64 {
    let mut r = (x as f64).sqrt() as u64;
    while r > 0 && (r as u128) * (r as u128) > x as u128 {
        r -= 1;
    }
    while ((r + 1) as u128) * ((r + 1) as u128) <= x as u128 {
        r += 1;
    }
    r
}

// ---------------------------------------------------------------- DAG
#[derive(Clone, Copy, Debug)]
struct Node {
    val: u64,
    op: u8,
    a: u32,
    b: u32,
    target: bool,
}

/// Operand reference inside a candidate rewrite.
#[derive(Clone, Copy, Debug)]
enum Opd {
    Pool(u32),
    New(u8),
}

#[derive(Clone, Debug)]
struct Cand {
    ins: Vec<(u8, Opd, Opd)>, // last one computes x
    form: u8,
}

struct PairEnt {
    val: u64,
    op: u8,
    a: u32,
    b: u32,
    next: u32,
}
const NIL: u32 = u32::MAX;

struct Puzzle {
    id: String,
    start: Vec<u64>,
    targets: Vec<u64>,
    limit: u64,
    prog: Vec<[u32; 4]>,
    budget: f64,
}

struct State {
    nodes: Vec<Node>,
    idx: Map<u64, u32>,
    limit: u64,
    n_start: usize, // nodes[0..n_start] are distinct start values
    targets: Vec<u32>,
    needed: Vec<bool>,
    count: usize,
    // per-search scratch
    cons: Vec<Vec<u32>>,
    refc: Vec<u32>,
    dmark: Vec<u32>,
    stamp: u32,
    pair_head: Map<u64, u32>,
    pair_ents: Vec<PairEnt>,
    count_before_dbg: usize,
    form4: bool,
    form_stats: [usize; 8],
}

impl State {
    fn from_program(p: &Puzzle) -> Option<State> {
        let mut nodes = Vec::new();
        let mut idx: Map<u64, u32> = Map::default();
        for &v in &p.start {
            if !idx.contains_key(&v) {
                idx.insert(v, nodes.len() as u32);
                nodes.push(Node { val: v, op: OP_START, a: 0, b: 0, target: false });
            }
        }
        let n_start = nodes.len();
        let mut reg: Vec<Option<u64>> = vec![None; N_REG];
        for (i, &v) in p.start.iter().enumerate() {
            if i < N_REG {
                reg[i] = Some(v);
            }
        }
        for ins in &p.prog {
            let (op, i, j, d) = (ins[0] as u8, ins[1] as usize, ins[2] as usize, ins[3] as usize);
            let a = reg[i]?;
            let b = reg[j]?;
            let v = calc(op, a, b, p.limit)?;
            reg[d] = Some(v);
            if !idx.contains_key(&v) {
                let na = idx[&a];
                let nb = idx[&b];
                idx.insert(v, nodes.len() as u32);
                nodes.push(Node { val: v, op, a: na, b: nb, target: false });
            }
        }
        let mut targets = Vec::new();
        for &t in &p.targets {
            let n = *idx.get(&t)?;
            if !nodes[n as usize].target {
                nodes[n as usize].target = true;
                targets.push(n);
            }
        }
        let mut st = State {
            nodes,
            idx,
            limit: p.limit,
            n_start,
            targets,
            needed: Vec::new(),
            count: 0,
            cons: Vec::new(),
            refc: Vec::new(),
            dmark: Vec::new(),
            stamp: 0,
            pair_head: Map::default(),
            pair_ents: Vec::new(),
            count_before_dbg: 0,
            form4: std::env::var("POSTOPT_FORM4").is_ok(),
            form_stats: [0; 8],
        };
        st.count = st.recount()?;
        Some(st)
    }

    /// Recompute `needed` from targets; returns number of needed non-start nodes, None on cycle.
    fn recount(&mut self) -> Option<usize> {
        let n = self.nodes.len();
        let mut color = vec![0u8; n]; // 0 white 1 grey 2 black
        let mut cnt = 0usize;
        let mut stack: Vec<(u32, u8)> = Vec::new();
        for &t in &self.targets {
            if color[t as usize] != 0 {
                continue;
            }
            stack.push((t, 0));
            while let Some(&mut (x, ref mut stage)) = stack.last_mut() {
                let xi = x as usize;
                if (xi) < self.n_start {
                    color[xi] = 2;
                    stack.pop();
                    continue;
                }
                if *stage == 0 {
                    if color[xi] == 2 {
                        stack.pop();
                        continue;
                    }
                    if color[xi] == 1 {
                        return None;
                    }
                    color[xi] = 1;
                    *stage = 1;
                    let a = self.nodes[xi].a;
                    let ca = color[a as usize];
                    if ca == 1 {
                        return None;
                    }
                    if ca == 0 {
                        stack.push((a, 0));
                    }
                } else if *stage == 1 {
                    *stage = 2;
                    let b = self.nodes[xi].b;
                    let cb = color[b as usize];
                    if cb == 1 {
                        return None;
                    }
                    if cb == 0 {
                        stack.push((b, 0));
                    }
                } else {
                    color[xi] = 2;
                    cnt += 1;
                    stack.pop();
                }
            }
        }
        self.needed = color.iter().map(|&c| c == 2).collect();
        for i in 0..self.n_start {
            self.needed[i] = true; // start values are always available
        }
        Some(cnt)
    }

    fn rebuild_graph(&mut self) {
        let n = self.nodes.len();
        self.cons = vec![Vec::new(); n];
        self.refc = vec![0; n];
        if self.dmark.len() < n {
            self.dmark.resize(n, 0);
        }
        for x in self.n_start..n {
            if !self.needed[x] {
                continue;
            }
            let nd = self.nodes[x];
            self.cons[nd.a as usize].push(x as u32);
            self.refc[nd.a as usize] += 1;
            if nd.b != nd.a {
                self.cons[nd.b as usize].push(x as u32);
                self.refc[nd.b as usize] += 1;
            }
        }
    }

    fn pool(&self) -> Vec<u32> {
        (0..self.nodes.len() as u32).filter(|&i| self.needed[i as usize]).collect()
    }

    fn rebuild_pairs(&mut self) {
        let pool = self.pool();
        self.pair_head.clear();
        self.pair_ents.clear();
        let lim = self.limit;
        for (ii, &i) in pool.iter().enumerate() {
            let a = self.nodes[i as usize].val;
            for &j in &pool[ii..] {
                let b = self.nodes[j as usize].val;
                let (hi, lo, nh, nl) = if a >= b { (a, b, i, j) } else { (b, a, j, i) };
                if let Some(v) = calc(OP_ADD, a, b, lim) {
                    self.add_pair(v, OP_ADD, i, j);
                }
                if let Some(v) = calc(OP_MUL, a, b, lim) {
                    if lo > 1 {
                        self.add_pair(v, OP_MUL, i, j);
                    }
                }
                if let Some(v) = calc(OP_SUB, hi, lo, lim) {
                    self.add_pair(v, OP_SUB, nh, nl);
                }
                if lo > 1 {
                    if let Some(v) = calc(OP_DIV, hi, lo, lim) {
                        self.add_pair(v, OP_DIV, nh, nl);
                    }
                }
            }
        }
    }

    #[inline]
    fn add_pair(&mut self, v: u64, op: u8, a: u32, b: u32) {
        if self.pair_ents.len() >= MAX_PAIR_ENTRIES {
            return;
        }
        if let Some(&n) = self.idx.get(&v) {
            if self.needed[n as usize] {
                return; // already available
            }
        }
        let e = self.pair_ents.len() as u32;
        let head = self.pair_head.entry(v).or_insert(NIL);
        self.pair_ents.push(PairEnt { val: v, op, a, b, next: *head });
        *head = e;
    }

    /// Mark x and all needed nodes depending on x with the current stamp.
    fn mark_desc(&mut self, x: u32) {
        self.stamp += 1;
        let s = self.stamp;
        let mut st = vec![x];
        self.dmark[x as usize] = s;
        while let Some(y) = st.pop() {
            for k in 0..self.cons[y as usize].len() {
                let z = self.cons[y as usize][k];
                if self.dmark[z as usize] != s {
                    self.dmark[z as usize] = s;
                    st.push(z);
                }
            }
        }
    }

    #[inline]
    fn usable(&self, n: u32) -> bool {
        self.needed[n as usize] && self.dmark[n as usize] != self.stamp
    }

    /// Number of non-target, non-start nodes that become dead if x's derivation is dropped.
    fn exclusive(&mut self, x: u32) -> usize {
        let mut touched: Vec<u32> = Vec::new();
        let mut cnt = 0;
        let nd = self.nodes[x as usize];
        let mut st = vec![nd.a];
        if nd.b != nd.a {
            st.push(nd.b);
        }
        while let Some(y) = st.pop() {
            let yi = y as usize;
            self.refc[yi] -= 1;
            touched.push(y);
            if self.refc[yi] == 0 && yi >= self.n_start && !self.nodes[yi].target && y != x {
                cnt += 1;
                let ny = self.nodes[yi];
                st.push(ny.a);
                if ny.b != ny.a {
                    st.push(ny.b);
                }
            }
        }
        for y in touched {
            self.refc[y as usize] += 1;
        }
        cnt
    }

    fn pair_iter(&self, v: u64) -> PairIter<'_> {
        PairIter { st: self, cur: *self.pair_head.get(&v).unwrap_or(&NIL) }
    }

    /// Collect candidate rewrites of x with up to kmax new instructions.
    fn search(&mut self, x: u32, kmax: usize, cands: &mut Vec<Cand>) {
        cands.clear();
        let xv = self.nodes[x as usize].val;
        let lim = self.limit;
        let pool: Vec<u32> = (0..self.nodes.len() as u32).filter(|&i| self.usable(i)).collect();
        // k = 1
        for e in self.pair_iter(xv) {
            if self.usable(e.a) && self.usable(e.b) {
                cands.push(Cand { ins: vec![(e.op, Opd::Pool(e.a), Opd::Pool(e.b))], form: 1 });
                if cands.len() >= CAND_CAP {
                    return;
                }
            }
        }
        // the pool may contain x's value derivable from usable values directly (pairs skip needed values,
        // and x itself is needed) -> scan the pool with inverses
        let mut inv = Vec::with_capacity(6);
        for &c in &pool {
            let cv = self.nodes[c as usize].val;
            inverses(xv, cv, lim, &mut inv);
            for &(w, op, wl) in &inv {
                if let Some(&n) = self.idx.get(&w) {
                    if self.usable(n) {
                        let ins = if wl { (op, Opd::Pool(n), Opd::Pool(c)) } else { (op, Opd::Pool(c), Opd::Pool(n)) };
                        cands.push(Cand { ins: vec![ins], form: 1 });
                        if cands.len() >= CAND_CAP {
                            return;
                        }
                    }
                }
            }
        }
        if kmax < 2 {
            return;
        }
        // k = 2 : x = w op c, w in pairs
        for &c in &pool {
            let cv = self.nodes[c as usize].val;
            inverses(xv, cv, lim, &mut inv);
            for &(w, op, wl) in &inv {
                for e in self.pair_iter(w) {
                    if self.usable(e.a) && self.usable(e.b) {
                        let last = if wl { (op, Opd::New(0), Opd::Pool(c)) } else { (op, Opd::Pool(c), Opd::New(0)) };
                        cands.push(Cand { ins: vec![(e.op, Opd::Pool(e.a), Opd::Pool(e.b)), last], form: 2 });
                        if cands.len() >= CAND_CAP {
                            return;
                        }
                    }
                }
            }
        }
        // x = w + w, x = w * w
        let mut selfs = Vec::new();
        if xv % 2 == 0 {
            selfs.push((xv / 2, OP_ADD));
        }
        let r = isqrt(xv);
        if r * r == xv && r > 1 {
            selfs.push((r, OP_MUL));
        }
        for (w, op) in selfs {
            for e in self.pair_iter(w) {
                if self.usable(e.a) && self.usable(e.b) {
                    cands.push(Cand {
                        ins: vec![(e.op, Opd::Pool(e.a), Opd::Pool(e.b)), (op, Opd::New(0), Opd::New(0))],
                        form: 2,
                    });
                }
            }
        }
        if kmax < 3 || cands.len() >= CAND_CAP {
            return;
        }
        // k = 3 (i): x = w1 op w2, both pairs
        let mut inv2 = Vec::with_capacity(6);
        for e1 in 0..self.pair_ents.len() {
            let pe = &self.pair_ents[e1];
            if !(self.usable(pe.a) && self.usable(pe.b)) {
                continue;
            }
            let (w1, op1, a1, b1) = (pe.val, pe.op, pe.a, pe.b);
            inverses(xv, w1, lim, &mut inv);
            for &(w2, op, wl) in &inv {
                if w2 < w1 && (op == OP_ADD || op == OP_MUL) {
                    continue; // symmetric duplicate
                }
                for e in self.pair_iter(w2) {
                    if self.usable(e.a) && self.usable(e.b) {
                        let last = if wl { (op, Opd::New(1), Opd::New(0)) } else { (op, Opd::New(0), Opd::New(1)) };
                        cands.push(Cand {
                            ins: vec![(op1, Opd::Pool(a1), Opd::Pool(b1)), (e.op, Opd::Pool(e.a), Opd::Pool(e.b)), last],
                            form: 3,
                        });
                        if cands.len() >= CAND_CAP {
                            return;
                        }
                        break;
                    }
                }
            }
        }
        // k = 3 (ii): x = u op c, u = w op d, w pair (rarely useful, expensive: off by default)
        if !self.form4 {
            return;
        }
        for &c in &pool {
            let cv = self.nodes[c as usize].val;
            inverses(xv, cv, lim, &mut inv);
            for &(u, opx, ul) in &inv {
                for &d in &pool {
                    let dv = self.nodes[d as usize].val;
                    inverses(u, dv, lim, &mut inv2);
                    for &(w, opu, wl) in &inv2 {
                        for e in self.pair_iter(w) {
                            if self.usable(e.a) && self.usable(e.b) {
                                let mid = if wl { (opu, Opd::New(0), Opd::Pool(d)) } else { (opu, Opd::Pool(d), Opd::New(0)) };
                                let last = if ul { (opx, Opd::New(1), Opd::Pool(c)) } else { (opx, Opd::Pool(c), Opd::New(1)) };
                                cands.push(Cand { ins: vec![(e.op, Opd::Pool(e.a), Opd::Pool(e.b)), mid, last], form: 4 });
                                if cands.len() >= CAND_CAP {
                                    return;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Apply candidate for x. Returns undo info, or None if invalid (state unchanged).
    fn apply(&mut self, x: u32, c: &Cand) -> Option<Undo> {
        let mut undo = Undo { saved: Vec::new(), created_from: self.nodes.len() };
        let mut newids: Vec<u32> = Vec::new();
        let last = c.ins.len() - 1;
        for (k, &(op, oa, ob)) in c.ins.iter().enumerate() {
            let a = match oa {
                Opd::Pool(n) => n,
                Opd::New(t) => newids[t as usize],
            };
            let b = match ob {
                Opd::Pool(n) => n,
                Opd::New(t) => newids[t as usize],
            };
            let av = self.nodes[a as usize].val;
            let bv = self.nodes[b as usize].val;
            let v = match calc(op, av, bv, self.limit) {
                Some(v) => v,
                None => {
                    self.revert(undo);
                    return None;
                }
            };
            if k == last {
                if v != self.nodes[x as usize].val {
                    self.revert(undo);
                    return None;
                }
                let nd = self.nodes[x as usize];
                undo.saved.push((x, nd.op, nd.a, nd.b));
                self.nodes[x as usize].op = op;
                self.nodes[x as usize].a = a;
                self.nodes[x as usize].b = b;
            } else if let Some(&n) = self.idx.get(&v) {
                let ni = n as usize;
                let fresh_here = ni >= undo.created_from || undo.saved.iter().any(|s| s.0 == n);
                let was_needed = ni < self.needed.len() && self.needed[ni];
                if n == x || (ni < self.dmark.len() && self.dmark[ni] == self.stamp && was_needed) {
                    self.revert(undo);
                    return None;
                }
                if !(was_needed || fresh_here) {
                    let nd = self.nodes[ni];
                    undo.saved.push((n, nd.op, nd.a, nd.b));
                    self.nodes[ni].op = op;
                    self.nodes[ni].a = a;
                    self.nodes[ni].b = b;
                }
                newids.push(n);
            } else {
                let n = self.nodes.len() as u32;
                self.nodes.push(Node { val: v, op, a, b, target: false });
                self.idx.insert(v, n);
                newids.push(n);
            }
        }
        Some(undo)
    }

    fn revert(&mut self, undo: Undo) {
        for &(n, op, a, b) in undo.saved.iter().rev() {
            let nd = &mut self.nodes[n as usize];
            nd.op = op;
            nd.a = a;
            nd.b = b;
        }
        while self.nodes.len() > undo.created_from {
            let nd = self.nodes.pop().unwrap();
            self.idx.remove(&nd.val);
        }
    }

    /// Shared-intermediate move: find one new value w = a op b (from the pair table) such that several
    /// needed nodes x can each be re-derived as `w op c` / `c op w` (c usable), freeing their private
    /// chains. Applies the best group that lowers the DAG count; returns true if one was applied.
    /// Single-node search cannot find these when each x alone only breaks even.
    fn joint_move(&mut self, rng: &mut Rng, start: &[u64], cur_len: usize) -> bool {
        // w value -> list of (x, ex, op, w_left, c)
        let mut groups: Map<u64, Vec<(u32, usize, u8, bool, u32)>> = Map::default();
        let order: Vec<u32> = (self.n_start as u32..self.nodes.len() as u32).filter(|&i| self.needed[i as usize]).collect();
        let mut inv = Vec::with_capacity(6);
        for &x in &order {
            let ex = self.exclusive(x);
            if ex == 0 {
                continue;
            }
            self.mark_desc(x);
            let xv = self.nodes[x as usize].val;
            let pool: Vec<u32> = (0..self.nodes.len() as u32).filter(|&i| self.usable(i)).collect();
            let mut seen_w: Vec<u64> = Vec::new();
            for &c in &pool {
                let cv = self.nodes[c as usize].val;
                inverses(xv, cv, self.limit, &mut inv);
                for &(w, op, wl) in &inv {
                    if seen_w.contains(&w) {
                        continue;
                    }
                    let ok = self.pair_iter(w).any(|e| self.usable(e.a) && self.usable(e.b));
                    if ok {
                        seen_w.push(w);
                        groups.entry(w).or_default().push((x, ex, op, wl, c));
                    }
                }
            }
        }
        let mut cands: Vec<(usize, u64, u64)> = groups
            .iter()
            .filter(|(_, g)| g.len() >= 2)
            .map(|(&w, g)| (g.iter().map(|t| t.1).sum::<usize>(), rng.next(), w))
            .filter(|&(sum, _, _)| sum >= 2)
            .collect();
        cands.sort_unstable_by(|a, b| b.cmp(a));
        for &(_, _, w) in cands.iter().take(JOINT_TRIES) {
            let g = groups[&w].clone();
            // pick an operand pair for w that is not a descendant of any x in the group (cycles are
            // also rejected by recount below)
            let e = match self.pair_iter(w).next() {
                Some(e) => e,
                None => continue,
            };
            let created_from = self.nodes.len();
            let mut saved: Vec<(u32, u8, u32, u32)> = Vec::new();
            let wn = match self.idx.get(&w) {
                Some(&n) => {
                    if self.needed[n as usize] {
                        continue;
                    }
                    let nd = self.nodes[n as usize];
                    saved.push((n, nd.op, nd.a, nd.b));
                    self.nodes[n as usize].op = e.op;
                    self.nodes[n as usize].a = e.a;
                    self.nodes[n as usize].b = e.b;
                    n
                }
                None => {
                    let n = self.nodes.len() as u32;
                    self.nodes.push(Node { val: w, op: e.op, a: e.a, b: e.b, target: false });
                    self.idx.insert(w, n);
                    n
                }
            };
            for &(x, _, op, wl, c) in &g {
                let nd = self.nodes[x as usize];
                saved.push((x, nd.op, nd.a, nd.b));
                let (a, b) = if wl { (wn, c) } else { (c, wn) };
                self.nodes[x as usize].op = op;
                self.nodes[x as usize].a = a;
                self.nodes[x as usize].b = b;
            }
            let r = self.eval();
            let shorter = r.map_or(false, |cnt| cnt < self.count) && {
                let saved_needed = std::mem::take(&mut self.needed);
                self.recount();
                let l = quick_len(&self.nodes, self.n_start, start, &self.needed).0;
                self.needed = saved_needed;
                l < cur_len
            };
            if shorter {
                self.count = self.recount().expect("acyclic");
                self.rebuild_graph();
                self.rebuild_pairs();
                return true;
            }
            for &(n, op, a, b) in saved.iter().rev() {
                let nd = &mut self.nodes[n as usize];
                nd.op = op;
                nd.a = a;
                nd.b = b;
            }
            while self.nodes.len() > created_from {
                let nd = self.nodes.pop().unwrap();
                self.idx.remove(&nd.val);
            }
        }
        false
    }

    /// Replace the DAG by a saved node vector (same start nodes / targets) and rebuild all indexes.
    fn restore(&mut self, nodes: &[Node]) {
        self.nodes = nodes.to_vec();
        self.idx.clear();
        for (i, nd) in self.nodes.iter().enumerate() {
            self.idx.insert(nd.val, i as u32);
        }
        self.count = self.recount().expect("saved DAG is acyclic");
        self.rebuild_graph();
        self.rebuild_pairs();
    }

    /// Apply `moves` random rewrites that may worsen the DAG count by up to kick_slack() each.
    fn kick(&mut self, rng: &mut Rng, cands: &mut Vec<Cand>, moves: usize) {
        for _ in 0..moves {
            let live: Vec<u32> = (self.n_start as u32..self.nodes.len() as u32).filter(|&i| self.needed[i as usize]).collect();
            if live.is_empty() {
                return;
            }
            let x = live[rng.below(live.len())];
            let ex = self.exclusive(x);
            let kmax = (ex + 1).clamp(1, 3);
            self.mark_desc(x);
            self.search(x, kmax, cands);
            let old = (self.nodes[x as usize].op, self.nodes[x as usize].a, self.nodes[x as usize].b);
            let mut ok: Vec<usize> = Vec::new();
            for (ci, c) in cands.iter().enumerate() {
                if let Some(u) = self.apply(x, c) {
                    let n = self.nodes[x as usize];
                    let r = if (n.op, n.a, n.b) == old { None } else { self.eval() };
                    self.revert(u);
                    if let Some(cnt) = r {
                        if cnt <= self.count + kick_slack() {
                            ok.push(ci);
                        }
                    }
                }
            }
            if ok.is_empty() {
                continue;
            }
            let ci = ok[rng.below(ok.len())];
            let _ = self.apply(x, &cands[ci]).expect("re-apply");
            self.count = self.recount().expect("acyclic");
            self.rebuild_graph();
            self.rebuild_pairs();
        }
    }

    /// Count needed nodes without disturbing `needed` (cycle -> None).
    fn eval(&mut self) -> Option<usize> {
        let saved = std::mem::take(&mut self.needed);
        let r = self.recount();
        self.needed = saved;
        r
    }
}

struct Undo {
    saved: Vec<(u32, u8, u32, u32)>,
    created_from: usize,
}

struct PairIter<'a> {
    st: &'a State,
    cur: u32,
}
struct PairRef {
    op: u8,
    a: u32,
    b: u32,
}
impl<'a> Iterator for PairIter<'a> {
    type Item = PairRef;
    fn next(&mut self) -> Option<PairRef> {
        if self.cur == NIL {
            return None;
        }
        let e = &self.st.pair_ents[self.cur as usize];
        self.cur = e.next;
        Some(PairRef { op: e.op, a: e.a, b: e.b })
    }
}

// ---------------------------------------------------------------- optimization driver
/// Emitted length of the current DAG under one quick schedule variant (0..4: by_index x pin).
fn quick_len_variant(nodes: &[Node], n_start: usize, start: &[u64], needed: &[bool], variant: usize) -> usize {
    let mut dummy = Rng(1);
    let sched = list_schedule_mode(nodes, n_start, needed, &mut dummy, false, variant & 2 != 0);
    emit(nodes, n_start, start, &sched, variant & 1 != 0).map_or(usize::MAX, |p| p.len())
}

/// Best emitted length over the quick schedule variants, and the variant achieving it.
fn quick_len(nodes: &[Node], n_start: usize, start: &[u64], needed: &[bool]) -> (usize, usize) {
    let mut dummy = Rng(1);
    let mut best = (usize::MAX, 0);
    for by_index in [false, true] {
        let sched = list_schedule_mode(nodes, n_start, needed, &mut dummy, false, by_index);
        for pin in [false, true] {
            if let Some(prog) = emit(nodes, n_start, start, &sched, pin) {
                let v = (by_index as usize) * 2 + pin as usize;
                if prog.len() < best.0 {
                    best = (prog.len(), v);
                }
                if best.0 == sched.len() {
                    return best;
                }
            }
        }
    }
    best
}

/// Max candidates (with the lowest DAG count) whose emitted length is evaluated per visit.
const EMIT_EVALS: usize = 4;
/// Re-run the full emission variant set every this many accepted (imperfectly emitted) moves.
const FULL_QL_EVERY: usize = 16;
/// Shared-intermediate groups tried per joint-move call (best estimated saving first).
const JOINT_TRIES: usize = 24;
/// Local-search passes without a new best before stopping (first descent).
const IDLE_PASSES_FIRST_DEFAULT: usize = 6;
fn idle_passes_first() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_IDLE_PASSES_FIRST", IDLE_PASSES_FIRST_DEFAULT))
}
/// Same, after a kick.
const IDLE_PASSES_KICKED_DEFAULT: usize = 2;
fn idle_passes_kicked() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_IDLE_PASSES_KICKED", IDLE_PASSES_KICKED_DEFAULT))
}
/// Restart from the best DAG before kicking when the current length exceeds best by more than this.
const RESTORE_SLACK_DEFAULT: usize = 2;
fn restore_slack() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_RESTORE_SLACK", RESTORE_SLACK_DEFAULT))
}
/// Number of random worsening rewrites per kick: min + below(spread).
const KICK_MOVES_MIN_DEFAULT: usize = 1;
fn kick_moves_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_KICK_MOVES_MIN", KICK_MOVES_MIN_DEFAULT))
}
/// See kick_moves_min.
const KICK_MOVES_SPREAD_DEFAULT: usize = 3;
fn kick_moves_spread() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_KICK_MOVES_SPREAD", KICK_MOVES_SPREAD_DEFAULT))
}
/// A kick move may increase the DAG count by at most this much.
const KICK_SLACK_DEFAULT: usize = 2;
fn kick_slack() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("POSTOPT_KICK_SLACK", KICK_SLACK_DEFAULT))
}

fn optimize(st: &mut State, start: &[u64], budget: f64, rng: &mut Rng, neutral: bool) -> (Vec<Node>, usize) {
    let t0 = Instant::now();
    st.rebuild_graph();
    st.rebuild_pairs();
    let (mut cur_len, mut variant) = quick_len(&st.nodes, st.n_start, start, &st.needed);
    let mut best_nodes = st.nodes.clone();
    let mut best = (cur_len, st.count);
    let mut since_pairs = 0usize;
    let mut cands = Vec::new();
    let mut idle_passes = 0;
    let mut scored: Vec<(usize, u64, usize)> = Vec::new();
    let dbg = std::env::var("POSTOPT_DEBUG").is_ok();
    let (mut t_search, mut t_eval, mut t_emit, mut visits, mut passes) = (0f64, 0f64, 0f64, 0usize, 0usize);
    let ils = std::env::var("POSTOPT_NO_ILS").is_err();
    let mut kicks = 0usize;
    let joint = std::env::var("POSTOPT_JOINT").is_ok(); // off by default: measured worse on practice
    let (mut joints, mut t_joint) = (0usize, 0f64);
    let (mut t_accept, mut t_ql, mut accepts, mut rebuilds) = (0f64, 0f64, 0usize, 0usize);
    'outer: loop {
        passes += 1;
        let mut order: Vec<u32> = (st.n_start as u32..st.nodes.len() as u32).filter(|&i| st.needed[i as usize]).collect();
        rng.shuffle(&mut order);
        let mut improved = false;
        let mut moved = false;
        for &x in &order {
            if t0.elapsed().as_secs_f64() > budget {
                break 'outer;
            }
            if !st.needed[x as usize] || (x as usize) < st.n_start {
                continue;
            }
            let ex = st.exclusive(x);
            let kmax = if neutral { (ex + 1).min(3) } else { ex.min(3) };
            if kmax == 0 {
                continue;
            }
            st.mark_desc(x);
            let ts = Instant::now();
            st.search(x, kmax, &mut cands);
            t_search += ts.elapsed().as_secs_f64();
            visits += 1;
            if cands.is_empty() {
                continue;
            }
            let old = (st.nodes[x as usize].op, st.nodes[x as usize].a, st.nodes[x as usize].b);
            scored.clear();
            let te = Instant::now();
            for (ci, c) in cands.iter().enumerate() {
                if let Some(u) = st.apply(x, c) {
                    let same = {
                        let n = st.nodes[x as usize];
                        (n.op, n.a, n.b) == old
                    };
                    let r = if same { None } else { st.eval() };
                    st.revert(u);
                    if let Some(cnt) = r {
                        if cnt <= st.count {
                            scored.push((cnt, rng.next(), ci));
                        }
                    }
                }
            }
            if scored.is_empty() {
                continue;
            }
            scored.sort_unstable();
            t_eval += te.elapsed().as_secs_f64();
            let tm = Instant::now();
            let mut pick: Option<(usize, usize, usize)> = None; // (len, cnt, ci)
            for &(cnt, _, ci) in scored.iter().take(EMIT_EVALS) {
                let u = st.apply(x, &cands[ci]).expect("re-apply");
                let saved = std::mem::take(&mut st.needed);
                let ok = st.recount().is_some();
                let len = if ok { quick_len_variant(&st.nodes, st.n_start, start, &st.needed, variant) } else { usize::MAX };
                st.needed = saved;
                st.revert(u);
                if len < usize::MAX && pick.map_or(true, |(bl, bc, _)| (len, cnt) < (bl, bc)) {
                    pick = Some((len, cnt, ci));
                }
                if len == cnt {
                    break; // emission is perfect (len >= cnt always) and candidates are sorted by cnt
                }
            }
            t_emit += tm.elapsed().as_secs_f64();
            if let Some((len, cnt, ci)) = pick {
                if len < cur_len || (len == cur_len && (cnt < st.count || neutral)) {
                    let ta = Instant::now();
                    accepts += 1;
                    let created_before = st.nodes.len();
                    st.count_before_dbg = st.count;
                    let _ = st.apply(x, &cands[ci]).expect("re-apply");
                    st.count = st.recount().expect("acyclic");
                    st.rebuild_graph();
                    // the variant estimate `len` is exact for that variant; another variant can only be
                    // shorter, so re-run the full set only when emission is imperfect, now and then
                    let len = if len > cnt && (len < cur_len || accepts % FULL_QL_EVERY == 0) {
                        let (full, v) = quick_len(&st.nodes, st.n_start, start, &st.needed);
                        variant = v;
                        full.min(len)
                    } else {
                        len
                    };
                    cur_len = len;
                    t_ql += ta.elapsed().as_secs_f64();
                    since_pairs += 1;
                    if st.nodes.len() > created_before || since_pairs >= PAIR_REBUILD_EVERY || (len, cnt) < best {
                        st.rebuild_pairs();
                        since_pairs = 0;
                        rebuilds += 1;
                    }
                    t_accept += ta.elapsed().as_secs_f64();
                    moved = true;
                    if cnt < st.count_before_dbg {
                        st.form_stats[cands[ci].form as usize] += st.count_before_dbg - cnt;
                    }
                    if (len, cnt) < best {
                        best = (len, cnt);
                        best_nodes = st.nodes.clone();
                        improved = true;
                    }
                }
            }
        }
        if joint && t0.elapsed().as_secs_f64() < budget {
            let tj = Instant::now();
            while st.joint_move(rng, start, cur_len) {
                joints += 1;
                let (l, v) = quick_len(&st.nodes, st.n_start, start, &st.needed);
                cur_len = l;
                variant = v;
                if (cur_len, st.count) < best {
                    best = (cur_len, st.count);
                    best_nodes = st.nodes.clone();
                    improved = true;
                }
                if t0.elapsed().as_secs_f64() > budget {
                    break;
                }
            }
            t_joint += tj.elapsed().as_secs_f64();
        }
        if improved {
            idle_passes = 0;
        } else {
            idle_passes += 1;
        }
        let idle_limit = if kicks == 0 { idle_passes_first() } else { idle_passes_kicked() };
        if !moved || idle_passes >= idle_limit {
            let lower_bound = st.targets.iter().filter(|&&t| (t as usize) >= st.n_start).count();
            if !ils || t0.elapsed().as_secs_f64() > budget || best.0 <= lower_bound {
                break;
            }
            // iterated local search: restart from the best DAG when we drifted, then kick
            if (cur_len, st.count) > (best.0 + restore_slack(), usize::MAX) || rng.below(4) == 0 {
                st.restore(&best_nodes);
                since_pairs = 0;
            }
            let nk = kick_moves_min() + rng.below(kick_moves_spread());
            st.kick(rng, &mut cands, nk);
            let (l, v) = quick_len(&st.nodes, st.n_start, start, &st.needed);
            cur_len = l;
            variant = v;
            kicks += 1;
            idle_passes = 0;
        }
    }
    if dbg {
        eprintln!("  joints={joints} t_joint={t_joint:.2}");
        eprintln!("  kicks={kicks} accepts={accepts} rebuilds={rebuilds} t_accept={t_accept:.2} t_ql={t_ql:.2}");
        eprintln!("  passes={passes} visits={visits} search={t_search:.2} eval={t_eval:.2} emit={t_emit:.2} pairs={}", st.pair_ents.len());
    }
    (best_nodes, best.0)
}

// ---------------------------------------------------------------- emission
struct Emitter<'a> {
    nodes: &'a [Node],
    n_start: usize,
    uses: Vec<Vec<usize>>,
    reg_of: Vec<i32>,
    regc: [i32; N_REG],
    out: Vec<[u32; 4]>,
}

impl<'a> Emitter<'a> {
    fn future_use(&self, n: usize, p: usize) -> Option<usize> {
        let u = &self.uses[n];
        let k = u.partition_point(|&q| q <= p);
        u.get(k).copied()
    }

    /// Rough cost of recomputing n now (1 + cost of operands not in registers).
    fn remat_cost(&self, n: usize, depth: usize) -> usize {
        if n < self.n_start {
            return if self.reg_of[n] >= 0 { 0 } else { 1000 };
        }
        if depth > 3 {
            return 8;
        }
        let nd = self.nodes[n];
        let mut c = 1;
        for o in [nd.a as usize, nd.b as usize] {
            if self.reg_of[o] < 0 {
                c += self.remat_cost(o, depth + 1);
            }
        }
        c
    }

    fn pick(&mut self, p: usize, prot: &[u32]) -> Option<usize> {
        let mut evict: Option<(usize, f64)> = None;
        for r in 0..N_REG {
            let c = self.regc[r];
            if c < 0 {
                return Some(r);
            }
            if prot.contains(&(c as u32)) {
                continue;
            }
            match self.future_use(c as usize, p) {
                None => return Some(r),
                Some(q) => {
                    if (c as usize) < self.n_start {
                        continue; // cannot rematerialize a start value
                    }
                    let n_uses = self.uses[c as usize].len() - self.uses[c as usize].partition_point(|&u| u <= p);
                    let cost = (self.remat_cost(c as usize, 0) * n_uses.min(4)) as f64;
                    let score = (q - p) as f64 / cost;
                    if evict.map_or(true, |(_, bs)| score > bs) {
                        evict = Some((r, score));
                    }
                }
            }
        }
        evict.map(|(r, _)| r)
    }

    fn materialize(&mut self, n: u32, p: usize, prot: &mut Vec<u32>, depth: usize) -> bool {
        if depth > 64 || self.out.len() > MAX_INSTR {
            return false;
        }
        let nd = self.nodes[n as usize];
        for (o, other) in [(nd.a, nd.b), (nd.b, nd.a)] {
            if self.reg_of[o as usize] < 0 {
                if (o as usize) < self.n_start {
                    return false;
                }
                prot.push(other);
                prot.push(n);
                let ok = self.materialize(o, p, prot, depth + 1);
                prot.pop();
                prot.pop();
                if !ok {
                    return false;
                }
            }
        }
        // operands must still be in registers: protect them while picking only if they are in prot
        let ra = self.reg_of[nd.a as usize];
        let rb = self.reg_of[nd.b as usize];
        if ra < 0 || rb < 0 {
            return false;
        }
        let d = match self.pick(p, prot) {
            Some(d) => d,
            None => return false,
        };
        let old = self.regc[d];
        if old >= 0 {
            self.reg_of[old as usize] = -1;
        }
        self.regc[d] = n as i32;
        self.reg_of[n as usize] = d as i32;
        self.out.push([nd.op as u32, ra as u32, rb as u32, d as u32]);
        true
    }
}

fn schedule(nodes: &[Node], n_start: usize, needed: &[bool], roots: &[u32]) -> Vec<u32> {
    let mut done = vec![false; nodes.len()];
    let mut sched = Vec::new();
    for i in 0..n_start {
        done[i] = true;
    }
    let mut st: Vec<(u32, bool)> = Vec::new();
    for &t in roots {
        st.push((t, false));
        while let Some((x, expanded)) = st.pop() {
            let xi = x as usize;
            if done[xi] {
                continue;
            }
            if expanded {
                done[xi] = true;
                sched.push(x);
                continue;
            }
            st.push((x, true));
            let nd = nodes[xi];
            if !done[nd.b as usize] {
                st.push((nd.b, false));
            }
            if !done[nd.a as usize] {
                st.push((nd.a, false));
            }
        }
    }
    debug_assert!(sched.iter().all(|&x| needed[x as usize]));
    sched
}

/// Pressure-aware list scheduling: repeatedly emit the ready node that frees the most registers,
/// preferring the most recently readied one (keeps chains together).
fn list_schedule(nodes: &[Node], n_start: usize, needed: &[bool], rng: &mut Rng, noise: bool) -> Vec<u32> {
    list_schedule_mode(nodes, n_start, needed, rng, noise, false)
}

/// by_index: pick the ready node with the smallest index (reproduces the input program order).
fn list_schedule_mode(nodes: &[Node], n_start: usize, needed: &[bool], rng: &mut Rng, noise: bool, by_index: bool) -> Vec<u32> {
    let n = nodes.len();
    let mut remaining = vec![0u32; n]; // remaining consumers
    let mut cons: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut missing = vec![0u8; n];
    for x in n_start..n {
        if !needed[x] {
            continue;
        }
        let nd = nodes[x];
        for o in if nd.a == nd.b { vec![nd.a] } else { vec![nd.a, nd.b] } {
            remaining[o as usize] += 1;
            cons[o as usize].push(x as u32);
            if (o as usize) >= n_start {
                missing[x] += 1;
            }
        }
    }
    let mut ready: Vec<(u32, u64)> = Vec::new(); // (node, ready time)
    let mut clock = 0u64;
    for x in n_start..n {
        if needed[x] && missing[x] == 0 {
            ready.push((x as u32, clock));
        }
    }
    let mut sched = Vec::new();
    while !ready.is_empty() {
        let mut best = 0usize;
        let mut best_key = (i64::MIN, 0u64, 0u64);
        for (k, &(x, t)) in ready.iter().enumerate() {
            let nd = nodes[x as usize];
            let mut sc: i64 = 0;
            if nd.a == nd.b {
                if remaining[nd.a as usize] == 1 && (nd.a as usize) >= n_start {
                    sc += 1;
                }
            } else {
                for o in [nd.a, nd.b] {
                    if remaining[o as usize] == 1 && (o as usize) >= n_start {
                        sc += 1;
                    }
                }
            }
            if remaining[x as usize] > 0 {
                sc -= 1;
            }
            let tb = if noise { rng.next() } else { 0 };
            let key = if by_index { (0, u64::MAX - x as u64, 0) } else { (sc, t, tb) };
            if key > best_key {
                best_key = key;
                best = k;
            }
        }
        let (x, _) = ready.swap_remove(best);
        sched.push(x);
        clock += 1;
        let nd = nodes[x as usize];
        remaining[nd.a as usize] -= 1;
        if nd.b != nd.a {
            remaining[nd.b as usize] -= 1;
        }
        for k in 0..cons[x as usize].len() {
            let c = cons[x as usize][k];
            missing[c as usize] -= 1;
            if missing[c as usize] == 0 {
                ready.push((c, clock));
            }
        }
    }
    sched
}

fn max_live(nodes: &[Node], n_start: usize, sched: &[u32]) -> usize {
    let mut last = vec![usize::MAX; nodes.len()];
    for (p, &x) in sched.iter().enumerate() {
        let nd = nodes[x as usize];
        last[nd.a as usize] = p;
        last[nd.b as usize] = p;
    }
    let mut live: usize = (0..n_start).filter(|&i| last[i] != usize::MAX).count();
    let mut best = live;
    let mut ends = vec![0usize; sched.len() + 1];
    for i in 0..n_start {
        if last[i] != usize::MAX {
            ends[last[i]] += 1;
        }
    }
    for (p, &x) in sched.iter().enumerate() {
        if last[x as usize] != usize::MAX {
            ends[last[x as usize]] += 1;
        }
        live += 1;
        best = best.max(live);
        live -= ends[p];
        if last[x as usize] == usize::MAX { live -= 1; }
    }
    best
}

fn emit(nodes: &[Node], n_start: usize, start: &[u64], sched: &[u32], pin_start: bool) -> Option<Vec<[u32; 4]>> {
    let mut uses = vec![Vec::new(); nodes.len()];
    for (p, &x) in sched.iter().enumerate() {
        let nd = nodes[x as usize];
        uses[nd.a as usize].push(p);
        if nd.b != nd.a {
            uses[nd.b as usize].push(p);
        }
    }
    if pin_start {
        // start values can never be rematerialized: keep every used one alive until the end
        for i in 0..n_start {
            if !uses[i].is_empty() {
                uses[i].push(usize::MAX);
            }
        }
    }
    let mut em = Emitter { nodes, n_start, uses, reg_of: vec![-1; nodes.len()], regc: [-1; N_REG], out: Vec::new() };
    for (i, &v) in start.iter().enumerate() {
        if i >= N_REG {
            break;
        }
        let n = nodes.iter().position(|nd| nd.val == v)?; // start nodes come first
        if em.reg_of[n] < 0 {
            em.reg_of[n] = i as i32;
            em.regc[i] = n as i32;
        }
    }
    let mut prot = Vec::new();
    for (p, &x) in sched.iter().enumerate() {
        prot.clear();
        if !em.materialize(x, p, &mut prot, 0) {
            return None;
        }
    }
    Some(em.out)
}

/// Independent re-simulation of an emitted program.
fn check(prog: &[[u32; 4]], start: &[u64], targets: &[u64], limit: u64) -> bool {
    if prog.len() > MAX_INSTR {
        return false;
    }
    let mut reg: Vec<Option<u64>> = vec![None; N_REG];
    for (i, &v) in start.iter().enumerate() {
        if i < N_REG {
            reg[i] = Some(v);
        }
    }
    let mut need: std::collections::HashSet<u64> = targets.iter().copied().collect();
    for v in start {
        need.remove(v);
    }
    for ins in prog {
        let (a, b) = match (reg[ins[1] as usize], reg[ins[2] as usize]) {
            (Some(a), Some(b)) => (a, b),
            _ => return false,
        };
        let v = match calc(ins[0] as u8, a, b, limit) {
            Some(v) => v,
            None => return false,
        };
        reg[ins[3] as usize] = Some(v);
        need.remove(&v);
    }
    need.is_empty()
}

fn best_emission(nodes: &[Node], st: &State, p: &Puzzle, rng: &mut Rng) -> Option<Vec<[u32; 4]>> {
    let mut best: Option<Vec<[u32; 4]>> = None;
    let mut orders: Vec<Vec<u32>> = Vec::new();
    // target orders: by first appearance in input order, ascending value, descending value, random
    let mut tl = st.targets.clone();
    orders.push(tl.clone());
    tl.sort_by_key(|&t| nodes[t as usize].val);
    orders.push(tl.clone());
    tl.reverse();
    orders.push(tl.clone());
    for _ in 0..4 {
        rng.shuffle(&mut tl);
        orders.push(tl.clone());
    }
    let mut needed = vec![false; nodes.len()];
    {
        // compute needed for this node set
        let mut stck: Vec<u32> = st.targets.clone();
        while let Some(x) = stck.pop() {
            if needed[x as usize] {
                continue;
            }
            needed[x as usize] = true;
            if (x as usize) >= st.n_start {
                stck.push(nodes[x as usize].a);
                stck.push(nodes[x as usize].b);
            }
        }
    }
    let mut scheds: Vec<Vec<u32>> = orders.iter().map(|roots| schedule(nodes, st.n_start, &needed, roots)).collect();
    scheds.push(list_schedule(nodes, st.n_start, &needed, rng, false));
    scheds.push(list_schedule_mode(nodes, st.n_start, &needed, rng, false, true));
    for _ in 0..4 {
        scheds.push(list_schedule(nodes, st.n_start, &needed, rng, true));
    }
    let n_needed = needed[st.n_start..].iter().filter(|&&b| b).count();
    if std::env::var("POSTOPT_DEBUG").is_ok() {
        let ml: Vec<usize> = scheds.iter().map(|s| max_live(nodes, st.n_start, s)).collect();
        eprintln!("  maxlive {:?}", ml);
    }
    for pin in [false, true] {
        for sched in &scheds {
            if let Some(prog) = emit(nodes, st.n_start, &p.start, sched, pin) {
                if check(&prog, &p.start, &p.targets, p.limit) && best.as_ref().map_or(true, |b| prog.len() < b.len()) {
                    best = Some(prog);
                }
            }
            if best.as_ref().map_or(false, |b| b.len() == n_needed) {
                return best;
            }
        }
    }
    best
}

// ---------------------------------------------------------------- I/O
fn read_input() -> (Vec<Puzzle>, f64, bool) {
    let args: Vec<String> = std::env::args().collect();
    let budget: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let neutral: bool = args.get(2).map_or(true, |s| s != "0");
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).expect("stdin");
    let mut it = s.split_ascii_whitespace();
    let mut out = Vec::new();
    while let Some(tok) = it.next() {
        assert_eq!(tok, "P");
        let id = it.next().unwrap().to_string();
        let ns: usize = it.next().unwrap().parse().unwrap();
        let nt: usize = it.next().unwrap().parse().unwrap();
        let np: usize = it.next().unwrap().parse().unwrap();
        let limit: u64 = it.next().unwrap().parse().unwrap();
        let pbudget: f64 = it.next().unwrap().parse().unwrap();
        let start = (0..ns).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let targets = (0..nt).map(|_| it.next().unwrap().parse().unwrap()).collect();
        let prog = (0..np)
            .map(|_| {
                let op = match it.next().unwrap() {
                    "+" => OP_ADD,
                    "-" => OP_SUB,
                    "*" => OP_MUL,
                    "/" => OP_DIV,
                    o => panic!("bad op {o}"),
                } as u32;
                let i = it.next().unwrap().parse().unwrap();
                let j = it.next().unwrap().parse().unwrap();
                let d = it.next().unwrap().parse().unwrap();
                [op, i, j, d]
            })
            .collect();
        out.push(Puzzle { id, start, targets, limit, prog, budget: if pbudget > 0.0 { pbudget } else { budget } });
    }
    (out, budget, neutral)
}

fn seed_of(id: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in id.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h | 1
}

fn main() {
    let (puzzles, _budget, neutral) = read_input();
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    for p in &puzzles {
        let t0 = Instant::now();
        let mut rng = Rng(seed_of(&p.id));
        let mut result: Vec<[u32; 4]> = p.prog.clone();
        if let Some(mut st) = State::from_program(p) {
            let c0 = st.count;
            let (nodes, _qlen) = optimize(&mut st, &p.start, p.budget, &mut rng, neutral);
            st.nodes = nodes.clone();
            let opt = st.recount().unwrap_or(usize::MAX);
            let em = best_emission(&nodes, &st, p, &mut rng);
            let emlen = em.as_ref().map_or(0, |e| e.len());
            if let Some(prog) = em {
                if prog.len() < result.len() {
                    result = prog;
                }
            }
            eprintln!("{} forms={:?} in={} dag={} opt={} emit={} out={} t={:.2}", p.id, &st.form_stats[1..5], p.prog.len(), c0, opt, emlen, result.len(), t0.elapsed().as_secs_f64());
        } else {
            eprintln!("{} could not parse program into DAG; kept", p.id);
        }
        writeln!(w, "R {} {}", p.id, result.len()).unwrap();
        for ins in &result {
            writeln!(w, "{} {} {} {}", OP_CHARS[ins[0] as usize], ins[1], ins[2], ins[3]).unwrap();
        }
        w.flush().unwrap();
    }
}
