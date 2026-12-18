//! Whole-puzzle driver. The program is planned at value level with a pool that may hold more
//! than 48 values: a value stays usable as long as keeping it alive from its last use to now
//! never needs more than 48 registers at any step. Registers are assigned afterwards from the
//! exact lifetimes. Each round rebuilds the forward levels from the usable pool, searches every
//! uncovered target with a shared bound and emits the cheapest plan.

use crate::levels::*;
use crate::search::*;
use crate::NREG;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

pub type Instr = (u8, u8, u8, u8);

#[derive(Clone, Debug)]
pub struct EngParams {
    /// Among equal-cost targets: 0 smallest first, 1 largest first.
    pub tie: u32,
    /// Pool ranking bucket width in bits (smallest bucket is kept first, then most recent use).
    pub bucket: u32,
    /// Wall-clock budget in seconds; past it the search stops recursing.
    pub time_s: f64,
    /// Noise amplitude on the selection key (0 = deterministic) and its seed.
    pub noise: f64,
    pub seed: u64,
    /// Relation margin in bits: targets u < v with v = m*u +- d and bits(m) + bits(d) at least
    /// this much below bits(v) are linked; a built target with unbuilt linked targets is ranked
    /// first in the pool. 0 disables the relation analysis.
    pub rel: u32,
    /// Seed phase: number of one-instruction small values added before any target, as a
    /// fraction of the number of targets (capped by seed_max), and their size bound in bits.
    /// seed_big limits the phase to puzzles whose largest start value exceeds it.
    pub seed_frac: f64,
    pub seed_max: usize,
    pub seed_bits: u32,
    pub seed_big: u64,
    /// Coverage counted by the seed phase: new one-op values below 2^seed_cover.
    pub seed_cover: u32,
    /// Maximum number of pool values the levels are built from.
    pub wide: usize,
    /// Registers the lifetimes may use (48 by the rules; lower leaves slack).
    pub width: u32,
    /// Tie-break weight per doubling of the number of steps a pool value's lifetime would be
    /// extended by using it (0 = off): equal-cost plans prefer recently used values.
    pub ext_pen: u32,
}

impl Default for EngParams {
    fn default() -> Self {
        EngParams {
            tie: 1,
            bucket: 8,
            time_s: 120.0,
            noise: 0.0,
            seed: 1,
            rel: 12,
            seed_frac: 0.15,
            seed_max: 16,
            seed_bits: 10,
            seed_big: 64,
            seed_cover: 20,
            wide: 96,
            width: NREG as u32,
            ext_pen: 0,
        }
    }
}

pub struct Puzzle {
    pub limit: u64,
    pub start: Vec<u64>,
    pub targets: Vec<u64>,
}

pub fn apply(op: u8, a: u64, b: u64, limit: u64) -> Option<u64> {
    let v = match op {
        ADD => a.checked_add(b)?,
        SUB => {
            if a <= b {
                return None;
            }
            a - b
        }
        MUL => {
            let p = (a as u128) * (b as u128);
            if p > limit as u128 {
                return None;
            }
            p as u64
        }
        _ => {
            if b == 0 || a % b != 0 {
                return None;
            }
            a / b
        }
    };
    if v == 0 || v > limit {
        None
    } else {
        Some(v)
    }
}

/// A value-level instruction: result = a op b.
type Step = (u8, u64, u64, u64);

fn expand_ent(lv: &Levels, id: u32, steps: &mut Vec<Step>, have: &mut HashSet<u64>) -> u64 {
    let e = lv.ents[id as usize];
    if e.c == 0 || have.contains(&e.v) {
        return e.v;
    }
    let va = expand_ent(lv, e.a, steps, have);
    let vb = expand_ent(lv, e.b, steps, have);
    steps.push((e.op, va, vb, e.v));
    have.insert(e.v);
    e.v
}

/// Flatten a plan into value-level steps, skipping values that already exist.
pub fn flatten(lv: &Levels, plan: &Plan, steps: &mut Vec<Step>, have: &mut HashSet<u64>) -> u64 {
    match plan {
        Plan::E(id) => expand_ent(lv, *id, steps, have),
        Plan::Op(op, a, b) => {
            let va = flatten(lv, a, steps, have);
            let vb = flatten(lv, b, steps, have);
            let v = apply(*op, va, vb, lv.limit).unwrap_or_else(|| panic!("invalid plan step {op} {va} {vb}"));
            if !have.contains(&v) {
                steps.push((*op, va, vb, v));
                have.insert(v);
            }
            v
        }
    }
}

pub fn show(lv: &Levels, plan: &Plan) -> String {
    const OPS: [&str; 4] = ["+", "-", "*", "/"];
    match plan {
        Plan::E(id) => {
            let e = lv.ents[*id as usize];
            format!("{}~{}", e.v, e.c)
        }
        Plan::Op(op, a, b) => format!("({} {} {})", show(lv, a), OPS[*op as usize], show(lv, b)),
    }
}

/// One computed value: defined by step `def` (-1 for start values), last read by step `last`
/// (equal to `def` while it has not been read).
#[derive(Clone, Copy)]
struct Val {
    v: u64,
    def: i32,
    last: i32,
}

#[derive(Clone)]
struct State {
    vals: Vec<Val>,
    /// Latest instance of each value.
    cur: HashMap<u64, usize>,
    /// (op, instance a, instance b, result instance), one per instruction.
    steps: Vec<(u8, usize, usize, usize)>,
    /// Registers in use right after each step.
    occ: Vec<u32>,
    need: HashSet<u64>,
}

pub struct Engine<'a> {
    pub sp: &'a Params,
    pub ep: &'a EngParams,
    limit: u64,
    n_start: usize,
    st: State,
    /// Linked targets (see EngParams::rel), both directions.
    links: HashMap<u64, Vec<u64>>,
    rng: u64,
}

impl<'a> Engine<'a> {
    pub fn new(pz: &Puzzle, sp: &'a Params, ep: &'a EngParams) -> Engine<'a> {
        let mut vals = Vec::new();
        let mut cur = HashMap::new();
        for &v in &pz.start {
            cur.insert(v, vals.len());
            vals.push(Val { v, def: -1, last: -1 });
        }
        let need: HashSet<u64> = pz.targets.iter().copied().filter(|t| !cur.contains_key(t)).collect();
        let mut links: HashMap<u64, Vec<u64>> = HashMap::new();
        if ep.rel > 0 {
            let mut ts: Vec<u64> = pz.targets.clone();
            ts.sort();
            ts.dedup();
            for (i, &u) in ts.iter().enumerate() {
                for &v in &ts[i + 1..] {
                    let m = ((v as u128 + u as u128 / 2) / u as u128) as u64;
                    let d = (v as i128 - (m as i128) * (u as i128)).unsigned_abs() as u64;
                    if bits(m) + bits(d) + ep.rel <= bits(v) + 1 {
                        links.entry(u).or_default().push(v);
                        links.entry(v).or_default().push(u);
                    }
                }
            }
        }
        let st = State { vals, cur, steps: Vec::new(), occ: Vec::new(), need };
        Engine { sp, ep, limit: pz.limit, n_start: pz.start.len(), st, links, rng: ep.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1 }
    }

    fn rand(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }

    /// True when v is a built target that an unbuilt target is linked to.
    fn is_base(&self, v: u64) -> bool {
        self.links.get(&v).map_or(false, |l| l.iter().any(|w| self.st.need.contains(w)))
    }

    /// Steps over which instance x would newly hold a register if it were read by step n.
    fn ext_range(st: &State, x: usize, n: i32) -> std::ops::Range<usize> {
        let val = st.vals[x];
        let lo = val.last.max(val.def + 1).max(0);
        (lo as usize)..(n.max(lo) as usize)
    }

    /// The pool: every latest value instance that can be kept alive until now, ranked (bases of
    /// unbuilt targets, then small values, then recently used) and cut to `wide` values.
    fn pool(&self, black: &HashSet<u64>) -> Vec<(u64, u32)> {
        let st = &self.st;
        let n = st.steps.len() as i32;
        let cap = self.ep.width.min(NREG as u32);
        let mut cand: Vec<(u32, u32, i32, u64, usize)> = Vec::new();
        for (&v, &x) in &st.cur {
            if black.contains(&v) {
                continue;
            }
            if Self::ext_range(st, x, n).all(|k| st.occ[k] < cap) {
                cand.push((!self.is_base(v) as u32, bits(v) / self.ep.bucket, -st.vals[x].last, v, x));
            }
        }
        cand.sort_unstable();
        cand.truncate(self.ep.wide);
        let mut pool: Vec<(u64, u32)> = cand.iter().map(|c| (c.3, c.4 as u32)).collect();
        // Small values first: when the last level is truncated they are the chain operands kept.
        pool.sort_unstable();
        pool
    }

    /// Append value-level steps. On a register overflow nothing is changed and the value whose
    /// lifetime could not be extended is returned.
    fn commit(&mut self, steps: &[Step]) -> Result<(), u64> {
        let cap = self.ep.width.min(NREG as u32);
        let mut st = self.st.clone();
        for &(op, va, vb, v) in steps {
            let n = st.steps.len() as i32;
            let ia = *st.cur.get(&va).unwrap_or_else(|| panic!("operand {va} was never computed"));
            let ib = *st.cur.get(&vb).unwrap_or_else(|| panic!("operand {vb} was never computed"));
            for x in [ia, ib] {
                let r = Self::ext_range(&st, x, n);
                if r.clone().any(|k| st.occ[k] >= cap) {
                    return Err(st.vals[x].v);
                }
                for k in r {
                    st.occ[k] += 1;
                }
                st.vals[x].last = n;
            }
            let ix = st.vals.len();
            st.vals.push(Val { v, def: n, last: n });
            st.cur.insert(v, ix);
            st.occ.push(1);
            st.steps.push((op, ia, ib, ix));
            st.need.remove(&v);
        }
        self.st = st;
        Ok(())
    }

    /// Seed phase: add one-instruction small values that most enlarge the set of small values
    /// reachable in one more instruction.
    fn seed(&mut self, lv: &mut Levels, n: usize) {
        let none = HashSet::new();
        for _ in 0..n {
            if self.st.need.is_empty() || self.st.vals.len() + 1 >= self.ep.width as usize {
                return;
            }
            let pool = self.pool(&none);
            lv.wmul = 0;
            lv.w0.clear();
            lv.build(&pool, self.limit, 1, 0.0);
            let cover = 1u64 << self.ep.seed_cover.min(62);
            let small = 1u64 << self.ep.seed_bits.min(62);
            let mut best: Option<(usize, u32)> = None;
            let mut seen: Vec<u64> = Vec::new();
            for id in lv.level(1) {
                let v = lv.ents[id].v;
                if v > small {
                    continue;
                }
                seen.clear();
                let mut add = |x: u64| {
                    if x >= 1 && x <= cover && x <= lv.limit && lv.get(x) == NONE {
                        seen.push(x);
                    }
                };
                add(v + v);
                add(v.saturating_mul(v));
                for &(p, _) in &pool {
                    add(v + p);
                    add(v.saturating_mul(p));
                    add(v.abs_diff(p));
                    if p % v == 0 {
                        add(p / v);
                    } else if v % p == 0 {
                        add(v / p);
                    }
                }
                seen.sort_unstable();
                seen.dedup();
                // A seed that is itself a target is worth a full target.
                let gain = seen.len() as u32 + if self.st.need.contains(&v) { 1_000_000 } else { 0 };
                if best.map_or(true, |(_, g)| gain > g) {
                    best = Some((id, gain));
                }
            }
            let Some((id, _)) = best else { return };
            let mut steps = Vec::new();
            let mut have: HashSet<u64> = pool.iter().map(|x| x.0).collect();
            expand_ent(lv, id as u32, &mut steps, &mut have);
            if self.sp.verbose >= 1 {
                eprintln!("seed {}", lv.ents[id].v);
            }
            if self.commit(&steps).is_err() {
                return;
            }
        }
    }

    pub fn run(&mut self, start: &[u64]) {
        let t0 = Instant::now();
        let mut lv = Levels::new(self.sp.cap);
        if start.iter().copied().max().unwrap_or(0) > self.ep.seed_big {
            let n_seed = ((self.st.need.len() as f64 * self.ep.seed_frac) as usize).min(self.ep.seed_max);
            self.seed(&mut lv, n_seed);
        }
        let mut last_cost: HashMap<u64, u32> = HashMap::new();
        let mut fast = self.sp.clone();
        fast.depth = 0;
        let mut round = 0;
        let mut black: HashSet<u64> = HashSet::new();
        while !self.st.need.is_empty() {
            round += 1;
            let pool = self.pool(&black);
            lv.wmul = self.sp.wmul;
            lv.w0.clear();
            if self.ep.ext_pen > 0 {
                let n = self.st.steps.len() as i32;
                for &(_, x) in &pool {
                    let ext = Self::ext_range(&self.st, x as usize, n).len() as u32;
                    lv.w0.push((self.ep.ext_pen * (32 - (ext + 1).leading_zeros() - 1)).min(4000) as u16);
                }
            }
            lv.trunc_mode = self.sp.trunc_mode;
            lv.build(&pool, self.limit, self.sp.max_level, self.sp.partial_ratio);
            let late = t0.elapsed().as_secs_f64() > self.ep.time_s;
            let sp = if late { &fast } else { self.sp };
            let mut s = Search::new(&lv, sp);
            let mut order: Vec<u64> = self.st.need.iter().copied().collect();
            order.sort_by_key(|t| (last_cost.get(t).copied().unwrap_or(0), *t));
            // `best` is the lowest cost (in instructions) found this round.
            let mut best = INF / W;
            let mut best_key = f64::MAX;
            let mut chosen: Option<(u64, Plan)> = None;
            for &t in &order {
                match s.solve(t, 0, (best + 1) * W) {
                    Some((sc, pl)) => {
                        let c = sc / W;
                        last_cost.insert(t, c);
                        best = best.min(c);
                        let tb = (t as f64).log2() / 64.0;
                        let mut key = c as f64 + if self.ep.tie == 1 { -tb * 0.5 } else { tb * 0.5 };
                        if self.ep.noise > 0.0 {
                            key += self.rand() * self.ep.noise;
                        }
                        if key < best_key {
                            best_key = key;
                            chosen = Some((t, pl));
                        }
                    }
                    None => {
                        let lc = last_cost.entry(t).or_insert(0);
                        *lc = (*lc).max(best + 1);
                    }
                }
            }
            let (t, plan) = match chosen {
                Some(x) => x,
                None => {
                    let t = *order.iter().min().unwrap();
                    (t, s.descent(t))
                }
            };
            let mut steps = Vec::new();
            let mut have: HashSet<u64> = pool.iter().map(|x| x.0).collect();
            let v = flatten(&lv, &plan, &mut steps, &mut have);
            assert_eq!(v, t, "plan does not produce its target");
            if self.sp.verbose >= 1 {
                eprintln!(
                    "round {round} pool {} levels {} full {} ents {} t {} ({}b) est {} steps {} sweeps {} pairs {} q1 {} {:.2}s{}",
                    pool.len(),
                    lv.kmax(),
                    lv.full,
                    lv.ents.len(),
                    t,
                    bits(t),
                    best,
                    steps.len(),
                    s.n_sweep,
                    s.n_pairs,
                    s.n_q1,
                    t0.elapsed().as_secs_f64(),
                    if self.sp.verbose >= 2 { format!(" {}", show(&lv, &plan)) } else { String::new() }
                );
            }
            drop(s);
            match self.commit(&steps) {
                Ok(()) => {
                    black.clear();
                    assert!(!self.st.need.contains(&t));
                }
                Err(bad) => {
                    // The plan needs too many old values at once: plan again without this one.
                    if self.sp.verbose >= 1 {
                        eprintln!("  register overflow on {bad}, replanning without it");
                    }
                    assert!(black.insert(bad), "value {bad} was offered although it is blacklisted");
                }
            }
        }
    }

    /// Assign registers from the exact lifetimes and return the instruction list.
    pub fn program(&self) -> Vec<Instr> {
        let st = &self.st;
        let mut reg = vec![u8::MAX; st.vals.len()];
        let mut free: Vec<u8> = (self.n_start as u8..NREG as u8).rev().collect();
        for i in 0..self.n_start {
            reg[i] = i as u8;
            if st.vals[i].last < 0 {
                free.push(i as u8);
            }
        }
        let mut prog = Vec::with_capacity(st.steps.len());
        for (n, &(op, ia, ib, ix)) in st.steps.iter().enumerate() {
            let n = n as i32;
            let (ra, rb) = (reg[ia], reg[ib]);
            assert!(ra != u8::MAX && rb != u8::MAX, "operand has no register");
            if st.vals[ia].last == n {
                free.push(ra);
            }
            if ib != ia && st.vals[ib].last == n {
                free.push(rb);
            }
            let rx = free.pop().expect("lifetimes need more than 48 registers");
            reg[ix] = rx;
            if st.vals[ix].last == n {
                free.push(rx);
            }
            prog.push((op, ra, rb, rx));
        }
        prog
    }
}

/// Remove instructions whose result is never read and is not the first production of a target.
pub fn dce(pz: &Puzzle, prog: &[Instr]) -> Vec<Instr> {
    let mut regs = [0u64; NREG];
    for (i, &v) in pz.start.iter().enumerate() {
        regs[i] = v;
    }
    let mut need: HashSet<u64> = pz.targets.iter().copied().collect();
    for v in &pz.start {
        need.remove(v);
    }
    let mut keep = vec![false; prog.len()];
    for (k, &(op, i, j, d)) in prog.iter().enumerate() {
        let v = apply(op, regs[i as usize], regs[j as usize], pz.limit).expect("invalid program");
        regs[d as usize] = v;
        if need.remove(&v) {
            keep[k] = true;
        }
    }
    let mut live = [false; NREG];
    for k in (0..prog.len()).rev() {
        let (_, i, j, d) = prog[k];
        if keep[k] || live[d as usize] {
            keep[k] = true;
            live[d as usize] = false;
            live[i as usize] = true;
            live[j as usize] = true;
        }
    }
    prog.iter().zip(keep).filter(|(_, k)| *k).map(|(x, _)| *x).collect()
}

/// Replay a program under the calculator rules. Returns an error text when it is invalid.
pub fn validate(pz: &Puzzle, prog: &[Instr]) -> Result<(), String> {
    if prog.len() > 4096 {
        return Err(format!("too many instructions: {}", prog.len()));
    }
    let mut regs = [0u64; NREG];
    for (i, &v) in pz.start.iter().enumerate() {
        regs[i] = v;
    }
    let mut need: HashSet<u64> = pz.targets.iter().copied().collect();
    for v in &pz.start {
        need.remove(v);
    }
    for (k, &(op, i, j, d)) in prog.iter().enumerate() {
        let (a, b) = (regs[i as usize], regs[j as usize]);
        if a == 0 || b == 0 {
            return Err(format!("step {k}: undefined source"));
        }
        let v = apply(op, a, b, pz.limit).ok_or_else(|| format!("step {k}: illegal {op} {a} {b}"))?;
        regs[d as usize] = v;
        need.remove(&v);
    }
    if need.is_empty() {
        Ok(())
    } else {
        Err(format!("{} targets not produced", need.len()))
    }
}
