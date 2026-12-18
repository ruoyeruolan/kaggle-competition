//! Per-target search over the forward levels: exact one-op joins, two-pointer sums, a
//! product meet-in-the-middle sweep (t = A*B +- C with A, B, C all looked up), and bounded
//! recursion on the corrections that are not in the levels.

use crate::levels::*;
use std::collections::HashMap;

/// Score infinity (scores are cost * W + weight).
pub const INF: u32 = u32::MAX / 2;

#[derive(Clone, Debug)]
pub enum Plan {
    /// A value of the forward levels, by entry id.
    E(u32),
    Op(u8, Box<Plan>, Box<Plan>),
}

#[derive(Clone, Debug)]
pub struct Params {
    /// Entry cap of the forward levels (memory bound: about 60 bytes per entry in total).
    pub cap: usize,
    pub max_level: usize,
    pub partial_ratio: f64,
    /// Largest correction (in bits) the product sweep looks at.
    pub cbits: u32,
    /// The correction is also kept below t >> cmargin.
    pub cmargin: u32,
    /// Hard cap on the number of pairs one sweep may scan.
    pub pair_cap: usize,
    /// Same cap for the sweeps of recursive sub-solves.
    pub pair_cap_sub: usize,
    /// Near-miss candidates refined by a recursive solve, at depth 0 and below.
    pub topk: usize,
    pub topk_sub: usize,
    /// Recursion depth for corrections that are not in the levels.
    pub depth: u32,
    /// Number of cheapest entries used as the second operand of the one-op join.
    pub q1_cap: usize,
    /// Number of cheapest entries used as multiplier in the division descent.
    pub dd_cap: usize,
    /// Slope cap (bits per instruction) of the bit-length cost estimate.
    pub est_b: f64,
    /// Tie-break weight multiplier: among equal-cost plans prefer small new values (0 = off).
    pub wmul: u32,
    /// Fill order of a truncated level: 0 = every x with the smallest pool values,
    /// 1 = the smallest x with every pool value.
    pub trunc_mode: u32,
    pub verbose: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            cap: 1_600_000,
            max_level: 8,
            partial_ratio: 4.0,
            cbits: 30,
            cmargin: 12,
            pair_cap: 400_000,
            pair_cap_sub: 400_000,
            topk: 12,
            topk_sub: 4,
            depth: 1,
            q1_cap: 20_000,
            dd_cap: 20_000,
            est_b: 6.5,
            wmul: 1,
            trunc_mode: 0,
            verbose: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Cand {
    est: f32,
    base: u32,
    /// 0: t = A*B +- C (C recursive); 1: t = B +- C (C recursive); 2: t = A*X +- r (X recursive).
    kind: u8,
    neg: bool,
    a: u32,
    b: u32,
    val: u64,
}

pub struct Search<'a> {
    pub lv: &'a Levels,
    pub p: &'a Params,
    memo: HashMap<(u64, u32), (u32, Option<(u32, Plan)>)>,
    /// Entries [0, yend) are the second operands of the one-op join.
    yend: usize,
    ddend: usize,
    /// Lower bound on the score of a value that is not in the levels.
    min_cost: u32,
    wmul: u32,
    slope: f64,
    pub n_sweep: u64,
    pub n_pairs: u64,
    pub n_q1: u64,
}

impl<'a> Search<'a> {
    pub fn new(lv: &'a Levels, p: &'a Params) -> Search<'a> {
        let kmax = lv.kmax();
        let prefix_end = |cap: usize| {
            let mut end = lv.lv[1];
            for k in 1..=kmax {
                if lv.lv[k + 1] <= cap {
                    end = lv.lv[k + 1];
                } else {
                    break;
                }
            }
            end
        };
        let n = lv.ents.len().max(2) as f64;
        let slope = (0.7 * n.log2() / (kmax.max(1) as f64)).min(p.est_b).max(1.0);
        Search {
            lv,
            p,
            memo: HashMap::new(),
            yend: prefix_end(p.q1_cap),
            ddend: prefix_end(p.dd_cap),
            min_cost: (lv.full as u32 + 1) * W,
            wmul: lv.wmul,
            slope,
            n_sweep: 0,
            n_pairs: 0,
            n_q1: 0,
        }
    }

    /// Score of an entry.
    #[inline]
    fn c(&self, id: u32) -> u32 {
        self.lv.score(id)
    }

    /// Score of one instruction that produces v.
    #[inline]
    fn j(&self, v: u64) -> u32 {
        W + bits(v) * self.wmul
    }

    /// Bit-length estimate of the cost of a value that is not in the levels.
    #[inline]
    fn est(&self, v: u64) -> f32 {
        let e = 1.0 + bits(v) as f64 / self.slope;
        e.max((self.min_cost / W) as f64) as f32
    }

    /// Cheapest t = x op y with y among the cheapest entries and x anywhere in the levels.
    fn q1(&mut self, t: u64, bound: u32) -> Option<(u32, Plan)> {
        self.n_q1 += 1;
        let lv = self.lv;
        let lim = lv.limit;
        let mut best = bound;
        let mut bp: Option<(u8, u32, u32)> = None; // (op, first id, second id)
        let jt = self.j(t);
        for yi in 0..self.yend {
            let e = &lv.ents[yi];
            if (e.c as u32 + 1) * W >= best {
                break;
            }
            let cy = e.c as u32 * W + e.w as u32;
            let y = e.v;
            let yid = yi as u32;
            macro_rules! chk {
                ($x:expr, $op:expr, $xfirst:expr) => {{
                    let x: u64 = $x;
                    let id = lv.get(x);
                    if id != NONE {
                        let cost = if id == yid { cy + jt } else { cy + self.c(id) + jt };
                        if cost < best {
                            best = cost;
                            bp = Some(if $xfirst { ($op, id, yid) } else { ($op, yid, id) });
                        }
                    }
                }};
            }
            if t > y {
                chk!(t - y, ADD, true);
            } else if y > t {
                chk!(y - t, SUB, false);
            }
            if t + y <= lim {
                chk!(t + y, SUB, true);
            }
            if y > 1 {
                if t % y == 0 {
                    chk!(t / y, MUL, true);
                } else if y % t == 0 {
                    chk!(y / t, DIV, false);
                }
                let p = (t as u128) * (y as u128);
                if p <= lim as u128 {
                    chk!(p as u64, DIV, true);
                }
            }
        }
        bp.map(|(op, a, b)| (best, Plan::Op(op, Box::new(Plan::E(a)), Box::new(Plan::E(b)))))
    }

    /// Cheapest t = x + y or t = x - y with both anywhere in the levels.
    fn two_ptr(&self, t: u64, bound: u32) -> Option<(u32, Plan)> {
        let lv = self.lv;
        let n = lv.sv.len();
        if n == 0 {
            return None;
        }
        let mut best = bound;
        let mut bp: Option<(u8, u32, u32)> = None;
        let jt = self.j(t);
        // sums
        let mut i = 0usize;
        let mut j = lv.lower_bound(t);
        if j >= n {
            j = n - 1;
        }
        while i <= j {
            let s = lv.sv[i] + lv.sv[j];
            if s == t {
                let cost = if i == j { lv.ss[i] + jt } else { lv.ss[i] + lv.ss[j] + jt };
                if cost < best {
                    best = cost;
                    bp = Some((ADD, lv.sid[j], lv.sid[i]));
                }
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
        // differences x - y = t
        let mut i = 0usize;
        let mut j = lv.lower_bound(t + 1);
        while j < n && i < n {
            let d = lv.sv[j] - lv.sv[i].min(lv.sv[j]);
            if d == t {
                let cost = lv.ss[i] + lv.ss[j] + jt;
                if cost < best {
                    best = cost;
                    bp = Some((SUB, lv.sid[j], lv.sid[i]));
                }
                i += 1;
                j += 1;
            } else if d < t {
                j += 1;
            } else {
                i += 1;
            }
        }
        bp.map(|(op, a, b)| (best, Plan::Op(op, Box::new(Plan::E(a)), Box::new(Plan::E(b)))))
    }

    /// Product sweep: every pair A <= B of the levels with |t - A*B| <= cmax. Exact hits
    /// (correction 0 or in the levels) update the incumbent; the others become candidates.
    /// Also scans the additive window t = B +- C.
    fn sweep(&mut self, t: u64, cmax: u64, best: &mut u32, bp: &mut Option<Plan>, cands: &mut Vec<Cand>, want_cands: bool, pair_cap: usize) {
        self.n_sweep += 1;
        let lv = self.lv;
        let n = lv.sv.len();
        let lim = lv.limit as u128;
        let t128 = t as u128;
        let hi_t = t128 + cmax as u128;
        let lo_t = t.saturating_sub(cmax);
        let min_sub = self.min_cost;
        let jt = self.j(t);
        let mut pairs = 0usize;

        // Additive window.
        {
            let mut k = lv.lower_bound(lo_t.max(1));
            while k < n && (lv.sv[k] as u128) <= hi_t {
                let b = lv.sv[k];
                let cb = lv.ss[k];
                let (cv, neg) = if b > t { (b - t, true) } else { (t - b, false) };
                if cv != 0 && cb + jt < *best {
                    let id = lv.get(cv);
                    if id != NONE {
                        let cost = cb + self.c(id) + jt;
                        if cost < *best {
                            *best = cost;
                            let (pb, pc) = (Box::new(Plan::E(lv.sid[k])), Box::new(Plan::E(id)));
                            *bp = Some(Plan::Op(if neg { SUB } else { ADD }, pb, pc));
                        }
                    } else if want_cands && cb + jt + min_sub < *best {
                        cands.push(Cand { est: ((cb + jt) / W) as f32 + self.est(cv), base: cb + jt, kind: 1, neg, a: NONE, b: lv.sid[k], val: cv });
                    }
                }
                k += 1;
            }
        }

        let mut lo = n;
        for ia in 0..n {
            let a = lv.sv[ia];
            if a < 2 {
                continue;
            }
            if (a as u128) * (a as u128) > hi_t {
                break;
            }
            let ca = lv.ss[ia];
            let lowv = if lo_t == 0 { 1 } else { (lo_t - 1) / a + 1 };
            let highv = (hi_t / a as u128) as u64;
            while lo > 0 && lv.sv[lo - 1] >= lowv {
                lo -= 1;
            }
            if ca + W >= *best {
                continue;
            }
            let mut k = lo.max(ia);
            while k < n && lv.sv[k] <= highv {
                let cb = lv.ss[k];
                if ca + cb + W < *best {
                    let b = lv.sv[k];
                    let p = (a as u128) * (b as u128);
                    if p <= lim {
                        let p = p as u64;
                        let base = ca + cb + self.j(p);
                        if p == t {
                            if base < *best {
                                *best = base;
                                *bp = Some(Plan::Op(MUL, Box::new(Plan::E(lv.sid[ia])), Box::new(Plan::E(lv.sid[k]))));
                            }
                        } else if base + jt < *best {
                            let (cv, neg) = if p > t { (p - t, true) } else { (t - p, false) };
                            let id = lv.get(cv);
                            if id != NONE {
                                let cost = base + jt + self.c(id);
                                if cost < *best {
                                    *best = cost;
                                    let prod = Plan::Op(MUL, Box::new(Plan::E(lv.sid[ia])), Box::new(Plan::E(lv.sid[k])));
                                    *bp = Some(Plan::Op(if neg { SUB } else { ADD }, Box::new(prod), Box::new(Plan::E(id))));
                                }
                            } else if want_cands && base + jt + min_sub < *best {
                                cands.push(Cand { est: ((base + jt) / W) as f32 + self.est(cv), base: base + jt, kind: 0, neg, a: lv.sid[ia], b: lv.sid[k], val: cv });
                            }
                        }
                    }
                }
                k += 1;
                pairs += 1;
            }
            if pairs > pair_cap {
                break;
            }
        }
        self.n_pairs += pairs as u64;
    }

    /// Division descent candidates: t = A*X +- r with A cheap, r in the levels (or zero) and
    /// X = t div A not in the levels.
    fn div_cands(&self, t: u64, best: u32, cands: &mut Vec<Cand>) {
        let lv = self.lv;
        let lim = lv.limit as u128;
        let min_sub = self.min_cost;
        let jt = self.j(t);
        for ai in 0..self.ddend {
            let e = &lv.ents[ai];
            let a = e.v;
            if (e.c as u32 + 1) * W + min_sub >= best {
                break;
            }
            let ca = e.c as u32 * W + e.w as u32;
            if a < 2 || a > t / 2 {
                continue;
            }
            let q = t / a;
            let r = t - q * a;
            if r == 0 {
                if lv.get(q) == NONE && ca + jt + min_sub < best {
                    cands.push(Cand { est: ((ca + jt) / W) as f32 + self.est(q), base: ca + jt, kind: 2, neg: false, a: ai as u32, b: NONE, val: q });
                }
                continue;
            }
            if ca + 2 * W + min_sub >= best {
                continue;
            }
            let rid = lv.get(r);
            if rid != NONE && lv.get(q) == NONE {
                let base = ca + self.j(t - r) + jt + self.c(rid);
                if base + min_sub < best {
                    cands.push(Cand { est: (base / W) as f32 + self.est(q), base, kind: 2, neg: false, a: ai as u32, b: rid, val: q });
                }
            }
            if (a as u128) * (q as u128 + 1) <= lim {
                let r2 = a - r;
                let rid = lv.get(r2);
                if rid != NONE && lv.get(q + 1) == NONE {
                    let base = ca + self.j(t + r2) + jt + self.c(rid);
                    if base + min_sub < best {
                        cands.push(Cand { est: (base / W) as f32 + self.est(q + 1), base, kind: 2, neg: true, a: ai as u32, b: rid, val: q + 1 });
                    }
                }
            }
        }
    }

    fn cand_plan(c: &Cand, sub: Plan) -> Plan {
        match c.kind {
            0 => {
                let prod = Plan::Op(MUL, Box::new(Plan::E(c.a)), Box::new(Plan::E(c.b)));
                Plan::Op(if c.neg { SUB } else { ADD }, Box::new(prod), Box::new(sub))
            }
            1 => Plan::Op(if c.neg { SUB } else { ADD }, Box::new(Plan::E(c.b)), Box::new(sub)),
            _ => {
                let prod = Plan::Op(MUL, Box::new(Plan::E(c.a)), Box::new(sub));
                if c.b == NONE {
                    prod
                } else {
                    Plan::Op(if c.neg { SUB } else { ADD }, Box::new(prod), Box::new(Plan::E(c.b)))
                }
            }
        }
    }

    /// Cheapest plan for t with cost < bound, or None.
    pub fn solve(&mut self, t: u64, depth: u32, bound: u32) -> Option<(u32, Plan)> {
        let lv = self.lv;
        let id = lv.get(t);
        if id != NONE {
            let c = self.c(id);
            return if c < bound { Some((c, Plan::E(id))) } else { None };
        }
        let min_cost = self.min_cost;
        if bound <= min_cost {
            return None;
        }
        if let Some((sb, res)) = self.memo.get(&(t, depth)) {
            match res {
                Some((c, pl)) => {
                    // A found plan is the best this search can do for any bound above its cost.
                    if *sb >= bound || *c < bound {
                        return if *c < bound { Some((*c, pl.clone())) } else { None };
                    }
                }
                None => {
                    if *sb >= bound {
                        return None;
                    }
                }
            }
        }
        let mut best = bound;
        let mut bp: Option<Plan> = None;
        if let Some((c, pl)) = self.q1(t, best) {
            best = c;
            bp = Some(pl);
        }
        if depth == 0 && best > min_cost + W {
            if let Some((c, pl)) = self.two_ptr(t, best) {
                best = c;
                bp = Some(pl);
            }
        }
        if best > min_cost {
            let mut cands: Vec<Cand> = Vec::new();
            let want = depth < self.p.depth;
            let b = bits(t);
            let mut cb = self.p.cbits.min(b.saturating_sub(self.p.cmargin)).max(1);
            loop {
                cands.clear();
                let cmax = (1u64 << cb) - 1;
                let pc = if depth == 0 { self.p.pair_cap } else { self.p.pair_cap_sub };
                self.sweep(t, cmax.min(t - 1), &mut best, &mut bp, &mut cands, want, pc);
                // Widen the window when it produced nothing at all (sparse levels).
                if !(want && cands.is_empty() && bp.is_none() && cb + 1 < b) {
                    break;
                }
                cb = (cb + 4).min(b - 1);
            }
            if want {
                self.div_cands(t, best, &mut cands);
                let k = if depth == 0 { self.p.topk } else { self.p.topk_sub };
                if cands.len() > k {
                    cands.select_nth_unstable_by(k, |x, y| x.est.partial_cmp(&y.est).unwrap());
                    cands.truncate(k);
                }
                cands.sort_by(|x, y| x.est.partial_cmp(&y.est).unwrap());
                for cd in &cands {
                    if cd.base + min_cost >= best {
                        continue;
                    }
                    if let Some((c, sub)) = self.solve(cd.val, depth + 1, best - cd.base) {
                        best = cd.base + c;
                        bp = Some(Self::cand_plan(cd, sub));
                    }
                }
            }
        }
        let res = bp.map(|pl| (best, pl));
        self.memo.insert((t, depth), (bound, res.clone()));
        res
    }

    /// Always-terminating fallback: Horner descent t = a*q + r over the cheapest multiplier.
    pub fn descent(&mut self, t: u64) -> Plan {
        let lv = self.lv;
        let id = lv.get(t);
        if id != NONE {
            return Plan::E(id);
        }
        if let Some((_, pl)) = self.solve(t, self.p.depth, INF) {
            return pl;
        }
        // Largest level value a with 2 <= a and a*a <= t, preferring cheap ones.
        let mut pick: Option<(u32, u64)> = None;
        for ai in 0..self.ddend.max(lv.lv[1]) {
            let a = lv.ents[ai].v;
            if a >= 2 && (a as u128) * (a as u128) <= t as u128 {
                let key = lv.ents[ai].c as u64 * 1_000 + (64 - bits(a)) as u64;
                if pick.map_or(true, |(_, k)| key < k) {
                    pick = Some((ai as u32, key));
                }
            }
        }
        if let Some((ai, _)) = pick {
            let a = lv.ents[ai as usize].v;
            let (q, r) = (t / a, t % a);
            let prod = Plan::Op(MUL, Box::new(Plan::E(ai)), Box::new(self.descent(q)));
            if r == 0 {
                return prod;
            }
            return Plan::Op(ADD, Box::new(prod), Box::new(self.descent(r)));
        }
        // Last resort: t = (t - 1) + 1, with 1 = p / p.
        let one = lv.get(1);
        assert!(one != NONE && t > 1, "no way to build {t}");
        Plan::Op(ADD, Box::new(self.descent(t - 1)), Box::new(Plan::E(one)))
    }
}
