//! Mode-1 search: memoised branch-and-bound over three backward decompositions.
//!
//!   A  t = v +- R        v cheap and near t, R built recursively
//!   B  t = c*q +- R      c, q cheap, R built recursively
//!   C  t = c*X +- r      c cheap (pool or one op), r cheap or 0, X = t div c built recursively
//!
//! Every recursive value is at most t/2, so the recursion depth is logarithmic. Below the
//! branching depth the search continues greedily (one candidate per level) instead of
//! falling back to a binary chain.

use crate::engine::{apply, exact, Cheap, Found, FxMap, Opts, Plan};
use std::rc::Rc;

const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
/// Recursive values must shrink at least by this factor (guarantees termination).
const MIN_SHRINK: u64 = 2;
/// Neighbours of t in the sorted cheap list tried for decomposition A.
const NEIGH: usize = 3;
/// Maximum cost of the residual r in decomposition C.
const MAX_R_COST: u32 = 2;

#[derive(Clone, Copy)]
enum Kind {
    /// t = base (+ if plus) R
    Resid { base_a: u64, base_b: u64, base_op: u8, base_cost: u32, r: u64, plus: bool },
    /// t = c*x (+/-) r
    Div { c: u64, x: u64, r: u64, plus: bool, fixed: u32 },
    /// t = c*x (+/-) r with both x and r recursive
    Div2 { c: u64, x: u64, r: u64, plus: bool, cc: u32 },
}

struct Cand {
    score: f32,
    kind: Kind,
}

pub struct Search<'a> {
    pub ch: &'a Cheap,
    pub o: &'a Opts,
    memo: FxMap<u64, (u32, Found)>,
    pub nodes: u64,
}

#[inline]
fn bits(x: u64) -> u32 {
    64 - x.leading_zeros()
}

impl<'a> Search<'a> {
    pub fn new(ch: &'a Cheap, o: &'a Opts) -> Self {
        Search { ch, o, memo: FxMap::default(), nodes: 0 }
    }

    fn cost(&self, v: u64) -> Option<u32> {
        self.ch.cost(v)
    }

    fn est(&self, v: u64) -> f32 {
        if v == 0 {
            return 0.0;
        }
        if let Some(c) = self.cost(v) {
            return c as f32;
        }
        (self.o.est_a + self.o.est_b * bits(v) as f32).max(3.0)
    }

    fn binary(&self, t: u64) -> Found {
        let lim = self.ch.lim;
        let one_cost = self.cost(1).expect("1 must be cheap");
        let mut acc = Rc::new(Plan::Leaf(1));
        let one = acc.clone();
        let mut cost = one_cost;
        for i in (0..bits(t) - 1).rev() {
            let v = apply(ADD, acc.val(), acc.val(), lim).expect("binary double");
            acc = Rc::new(Plan::Op { op: ADD, v, l: acc.clone(), r: acc });
            cost += 1;
            if (t >> i) & 1 == 1 {
                let v = apply(ADD, acc.val(), 1, lim).expect("binary add");
                acc = Rc::new(Plan::Op { op: ADD, v, l: acc, r: one.clone() });
                cost += 1;
            }
        }
        Found { cost, plan: (*acc).clone() }
    }

    fn push(cands: &mut Vec<Cand>, k: usize, c: Cand) {
        if cands.len() < k {
            cands.push(c);
            return;
        }
        let (wi, ws) = cands
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c.score))
            .fold((0, f32::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
        if c.score < ws {
            cands[wi] = c;
        }
    }

    fn gather(&self, t: u64, k: usize, top: bool) -> Vec<Cand> {
        let ch = self.ch;
        let lim = ch.lim;
        let sorted = &ch.sorted;
        let cost_of = |v: u64| ch.map[&v].cost as u32;
        let mut cands: Vec<Cand> = Vec::with_capacity(k + 1);
        let half = t / MIN_SHRINK;
        // A: neighbours
        let idx = sorted.partition_point(|&x| x < t);
        for &v in &sorted[idx.saturating_sub(NEIGH)..(idx + NEIGH).min(sorted.len())] {
            let r = v.abs_diff(t);
            if r == 0 || r > half {
                continue;
            }
            let bc = cost_of(v);
            let score = bc as f32 + 1.0 + self.est(r);
            Self::push(
                &mut cands,
                k,
                Cand { score, kind: Kind::Resid { base_a: v, base_b: 0, base_op: 255, base_cost: bc, r, plus: v < t } },
            );
        }
        // B: products of two cheap values near t
        if top && self.o.top_b_all {
            // c ascending => t/c descending: one pointer replaces the binary searches.
            let sc = &ch.sorted_cost;
            let mut j = sorted.len();
            let mut worst = f32::INFINITY;
            for (ci, &c) in sorted.iter().enumerate() {
                if c < 2 {
                    continue;
                }
                if c as u128 * c as u128 > t as u128 {
                    break;
                }
                let qt = t / c;
                while j > 0 && sorted[j - 1] > qt {
                    j -= 1;
                }
                let cc = sc[ci] as u32;
                for jj in [j.wrapping_sub(1), j] {
                    if jj >= sorted.len() {
                        continue;
                    }
                    let bc = cc + sc[jj] as u32 + 1;
                    if bc as f32 >= worst {
                        continue;
                    }
                    let q = sorted[jj];
                    if let Some(p) = apply(MUL, c, q, lim) {
                        let r = p.abs_diff(t);
                        if r > half {
                            continue;
                        }
                        let score = bc as f32 + if r == 0 { 0.0 } else { 1.0 + self.est(r) };
                        if score >= worst {
                            continue;
                        }
                        Self::push(
                            &mut cands,
                            k,
                            Cand { score, kind: Kind::Resid { base_a: c, base_b: q, base_op: MUL, base_cost: bc, r, plus: p < t } },
                        );
                        if cands.len() >= k {
                            worst = cands.iter().map(|c| c.score).fold(f32::NEG_INFINITY, f32::max);
                        }
                    }
                }
            }
        } else {
            for &c in &ch.small {
                if c < 2 || c as u128 * c as u128 > t as u128 {
                    continue;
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
                        if r > half {
                            continue;
                        }
                        let bc = cc + ch.sorted_cost[jj] as u32 + 1;
                        let score = bc as f32 + if r == 0 { 0.0 } else { 1.0 + self.est(r) };
                        Self::push(
                            &mut cands,
                            k,
                            Cand { score, kind: Kind::Resid { base_a: c, base_b: q, base_op: MUL, base_cost: bc, r, plus: p < t } },
                        );
                    }
                }
            }
        }
        // C: division descent t = c*X +- r (every cheap divisor at the top level)
        let divs: &[u64] = if top && self.o.top_div_all { sorted } else { &ch.small };
        for &c in divs {
            if c < 2 || c > half {
                continue;
            }
            let cc = cost_of(c);
            let x = t / c;
            let r = t % c;
            if r == 0 {
                let score = cc as f32 + 1.0 + self.est(x);
                Self::push(&mut cands, k, Cand { score, kind: Kind::Div { c, x, r: 0, plus: true, fixed: cc + 1 } });
                continue;
            }
            match self.cost(r) {
                Some(rc) if rc <= MAX_R_COST => {
                    let fixed = cc + rc + 2;
                    let score = fixed as f32 + self.est(x);
                    Self::push(&mut cands, k, Cand { score, kind: Kind::Div { c, x, r, plus: true, fixed } });
                }
                _ if self.o.div2 => {
                    let score = (cc + 2) as f32 + self.est(x) + self.est(r);
                    Self::push(&mut cands, k, Cand { score, kind: Kind::Div2 { c, x, r, plus: true, cc } });
                }
                _ => {}
            }
            let r2 = c - r;
            if (c as u128) * ((x + 1) as u128) <= lim as u128 && x + 1 <= half {
                match self.cost(r2) {
                    Some(rc) if rc <= MAX_R_COST => {
                        let fixed = cc + rc + 2;
                        let score = fixed as f32 + self.est(x + 1);
                        Self::push(&mut cands, k, Cand { score, kind: Kind::Div { c, x: x + 1, r: r2, plus: false, fixed } });
                    }
                    _ if self.o.div2 => {
                        let score = (cc + 2) as f32 + self.est(x + 1) + self.est(r2);
                        Self::push(&mut cands, k, Cand { score, kind: Kind::Div2 { c, x: x + 1, r: r2, plus: false, cc } });
                    }
                    _ => {}
                }
            }
        }
        cands.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
        cands
    }

    /// Best plan for t. `depth` levels branch with the beam; deeper levels are greedy.
    pub fn go(&mut self, t: u64, depth: u32, top: bool) -> Found {
        if let Some((d, f)) = self.memo.get(&t) {
            if *d >= depth {
                return f.clone();
            }
        }
        self.nodes += 1;
        let ex = exact(self.ch, t, top && self.o.allow5);
        if let Some(f) = &ex {
            if f.cost <= 3 {
                return f.clone();
            }
        }
        let mut best = ex;
        let k = if top { self.o.top_k } else if depth > 0 { self.o.beam } else { 1 };
        let cands = self.gather(t, k, top);
        let lim = self.ch.lim;
        for c in cands {
            let lb = c.score.min(match c.kind {
                Kind::Resid { base_cost, .. } => base_cost as f32 + 2.0,
                Kind::Div { fixed, .. } => fixed as f32 + 1.0,
                Kind::Div2 { cc, .. } => cc as f32 + 4.0,
            });
            if let Some(b) = &best {
                if lb >= b.cost as f32 && depth == 0 {
                    continue;
                }
            }
            let nd = depth.saturating_sub(1);
            let cand = match c.kind {
                Kind::Div2 { c, x, r, plus, cc } => {
                    if let Some(b) = &best {
                        if cc + 4 >= b.cost {
                            continue;
                        }
                    }
                    let sx = self.go(x, nd, false);
                    if let Some(b) = &best {
                        if cc + 3 + sx.cost >= b.cost {
                            continue;
                        }
                    }
                    let sr = self.go(r, nd, false);
                    let p = apply(MUL, c, x, lim).expect("div2 mul");
                    let mul = Plan::Op { op: MUL, v: p, l: Rc::new(Plan::Leaf(c)), r: Rc::new(sx.plan) };
                    let op = if plus { ADD } else { SUB };
                    Found {
                        cost: cc + 2 + sx.cost + sr.cost,
                        plan: Plan::Op { op, v: t, l: Rc::new(mul), r: Rc::new(sr.plan) },
                    }
                }
                Kind::Resid { base_a, base_b, base_op, base_cost, r, plus } => {
                    if let Some(b) = &best {
                        if base_cost + 2 >= b.cost {
                            continue;
                        }
                    }
                    let base = if base_op == 255 {
                        Plan::Leaf(base_a)
                    } else {
                        let v = apply(base_op, base_a, base_b, lim).expect("base op");
                        Plan::Op { op: base_op, v, l: Rc::new(Plan::Leaf(base_a)), r: Rc::new(Plan::Leaf(base_b)) }
                    };
                    if r == 0 {
                        Found { cost: base_cost, plan: base }
                    } else {
                        let sub = self.go(r, nd, false);
                        let v = if plus { t } else { t };
                        let op = if plus { ADD } else { SUB };
                        debug_assert_eq!(apply(op, base.val(), sub.plan.val(), lim), Some(v));
                        Found {
                            cost: base_cost + 1 + sub.cost,
                            plan: Plan::Op { op, v, l: Rc::new(base), r: Rc::new(sub.plan) },
                        }
                    }
                }
                Kind::Div { c, x, r, plus, fixed } => {
                    if let Some(b) = &best {
                        if fixed + 1 >= b.cost {
                            continue;
                        }
                    }
                    let sub = self.go(x, nd, false);
                    let p = apply(MUL, c, x, lim).expect("div mul");
                    let mul = Plan::Op { op: MUL, v: p, l: Rc::new(Plan::Leaf(c)), r: Rc::new(sub.plan) };
                    if r == 0 {
                        Found { cost: fixed + sub.cost, plan: mul }
                    } else {
                        let op = if plus { ADD } else { SUB };
                        Found {
                            cost: fixed + sub.cost,
                            plan: Plan::Op { op, v: t, l: Rc::new(mul), r: Rc::new(Plan::Leaf(r)) },
                        }
                    }
                }
            };
            if best.as_ref().map_or(true, |b| cand.cost < b.cost) {
                best = Some(cand);
            }
        }
        let best = best.unwrap_or_else(|| self.binary(t));
        self.memo.insert(t, (depth, best.clone()));
        best
    }
}
