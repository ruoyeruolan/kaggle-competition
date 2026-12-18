//! Library levels (L0 registers, L1 one-op values, L2 two-op values), meet-in-the-middle
//! target queries, and the register-allocating emitter.
use std::collections::HashSet;

pub const NREG: usize = 48;
pub const ADD: u8 = 0;
pub const SUB: u8 = 1;
pub const MUL: u8 = 2;
pub const DIV: u8 = 3;
pub const OPCH: [char; 4] = ['+', '-', '*', '/'];
const INF: u32 = u32::MAX / 4;
const C_SHIFT: u32 = 30;
const IDX_MASK: u32 = (1 << C_SHIFT) - 1;

#[derive(Clone, Debug)]
pub struct Params {
    /// targets whose cheap cost is >= this get the deep query
    pub deep_from: u32,
    /// how many candidate targets get the deep query per step
    pub deep_k: usize,
    /// neighbours examined on each side in the nearest-value fallback
    pub near_k: usize,
    pub near_depth: u32,
    /// max number of L2 entries
    pub l2_cap: usize,
    /// tie-break: 0 = smallest target first, 1 = largest
    pub order: u32,
    /// 0 = old library queries, 1 = Horner/radix queries
    pub algo: u32,
    /// Horner recursion depth for the per-step scan and for the deep query
    pub depth_scan: u32,
    pub depth_deep: u32,
    /// quotient shifts tried per multiplier
    pub shifts: u32,
    /// use the greedy Horner chain instead of the binary fallback; its quotient shifts
    pub chain: u32,
    pub chain_shifts: u32,
    /// range-scan window 2^zbits and per-multiplier candidate cap
    pub zbits: u32,
    pub scan_cap: usize,
    pub small_bits: u32,
    pub small_keep: usize,
    /// basis phase: grow the register file to this many values before building targets
    pub basis_n: usize,
    /// evict non-target big values before already-built targets
    pub keep_targets: u32,
    /// lazy re-evaluation: on/off, minimum fresh evaluations per step, slack over best
    pub lazy: u32,
    pub lazy_min: usize,
    pub lazy_slack: u32,
    /// recursion-depth penalty for L1 multipliers in the Horner query
    pub l1_pen: u32,
    /// range scan also over L1 multipliers
    pub scan_l1: u32,
    /// branch-and-bound across targets in the scan and deep stages
    pub bnb: u32,
    /// dead-code elimination after solving
    pub dce: u32,
    /// Horner sub-queries also try L1 partners (complete cost-3/4 lookups)
    pub sub_l1: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            deep_from: 5,
            deep_k: 4,
            near_k: 6,
            near_depth: 1,
            l2_cap: 2_000_000,
            order: 1,
            algo: 1,
            depth_scan: 0,
            depth_deep: 3,
            shifts: 1,
            chain: 1,
            chain_shifts: 2,
            zbits: 0,
            scan_cap: 4000,
            small_bits: 14,
            small_keep: 32,
            basis_n: 8,
            keep_targets: 0,
            lazy: 0,
            lazy_min: 4,
            lazy_slack: 0,
            l1_pen: 1,
            scan_l1: 1,
            bnb: 1,
            dce: 1,
            sub_l1: 0,
        }
    }
}

impl Params {
    pub fn set(&mut self, k: &str, v: &str) {
        let n: u64 = v.parse().unwrap_or_else(|_| panic!("bad param value {k}={v}"));
        match k {
            "deep_from" => self.deep_from = n as u32,
            "deep_k" => self.deep_k = n as usize,
            "near_k" => self.near_k = n as usize,
            "near_depth" => self.near_depth = n as u32,
            "l2_cap" => self.l2_cap = n as usize,
            "order" => self.order = n as u32,
            "algo" => self.algo = n as u32,
            "depth_scan" => self.depth_scan = n as u32,
            "depth_deep" => self.depth_deep = n as u32,
            "shifts" => self.shifts = n as u32,
            "chain" => self.chain = n as u32,
            "chain_shifts" => self.chain_shifts = n as u32,
            "zbits" => self.zbits = n as u32,
            "scan_cap" => self.scan_cap = n as usize,
            "small_bits" => self.small_bits = n as u32,
            "small_keep" => self.small_keep = n as usize,
            "basis_n" => self.basis_n = n as usize,
            "keep_targets" => self.keep_targets = n as u32,
            "lazy" => self.lazy = n as u32,
            "lazy_min" => self.lazy_min = n as usize,
            "lazy_slack" => self.lazy_slack = n as u32,
            "l1_pen" => self.l1_pen = n as u32,
            "scan_l1" => self.scan_l1 = n as u32,
            "bnb" => self.bnb = n as u32,
            "dce" => self.dce = n as u32,
            "sub_l1" => self.sub_l1 = n as u32,
            _ => panic!("unknown param {k}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ins {
    pub op: u8,
    pub i: u8,
    pub j: u8,
    pub d: u8,
}

#[inline]
pub fn apply(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    match op {
        ADD => {
            let v = a as u128 + b as u128;
            (v <= lim as u128).then_some(v as u64)
        }
        SUB => (a > b).then(|| a - b),
        MUL => {
            let v = a as u128 * b as u128;
            (v <= lim as u128).then_some(v as u64)
        }
        _ => (b != 0 && a % b == 0).then(|| a / b),
    }
}

// ---------------------------------------------------------------- hash map u64 -> u32
pub struct HMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    bits: u32,
    len: usize,
}

impl HMap {
    pub fn new() -> Self {
        HMap { keys: vec![0; 1 << 10], vals: vec![0; 1 << 10], bits: 10, len: 0 }
    }
    pub fn reset(&mut self, expect: usize) {
        let mut bits = 10;
        while (1usize << bits) < expect * 2 {
            bits += 1;
        }
        if bits != self.bits {
            self.keys = vec![0; 1 << bits];
            self.vals = vec![0; 1 << bits];
            self.bits = bits;
        } else {
            self.keys.fill(0);
        }
        self.len = 0;
    }
    #[inline]
    fn slot(&self, k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - self.bits)) as usize
    }
    #[inline]
    pub fn get(&self, k: u64) -> Option<u32> {
        let mask = (1usize << self.bits) - 1;
        let mut i = self.slot(k);
        loop {
            let kk = self.keys[i];
            if kk == k {
                return Some(self.vals[i]);
            }
            if kk == 0 {
                return None;
            }
            i = (i + 1) & mask;
        }
    }
    fn grow(&mut self) {
        let old_k = std::mem::take(&mut self.keys);
        let old_v = std::mem::take(&mut self.vals);
        self.bits += 1;
        self.keys = vec![0; 1 << self.bits];
        self.vals = vec![0; 1 << self.bits];
        self.len = 0;
        for (k, v) in old_k.into_iter().zip(old_v) {
            if k != 0 {
                self.insert(k, v);
            }
        }
    }
    /// Inserts if absent; returns true when inserted.
    #[inline]
    pub fn insert(&mut self, k: u64, v: u32) -> bool {
        if (self.len + 1) * 10 > (7usize << self.bits) {
            self.grow();
        }
        let mask = (1usize << self.bits) - 1;
        let mut i = self.slot(k);
        loop {
            let kk = self.keys[i];
            if kk == k {
                return false;
            }
            if kk == 0 {
                self.keys[i] = k;
                self.vals[i] = v;
                self.len += 1;
                return true;
            }
            i = (i + 1) & mask;
        }
    }
}

// ---------------------------------------------------------------- expressions
/// Search-side expression: leaves are level references or literal values already in registers.
#[derive(Clone, Debug)]
pub enum E {
    R(u32),
    V(u64),
    B(u8, Box<E>, Box<E>),
}

/// Concrete expression tree with computed values.
#[derive(Clone, Debug)]
pub enum X {
    L(u64),
    B(u8, u64, Box<X>, Box<X>),
}

impl X {
    pub fn val(&self) -> u64 {
        match self {
            X::L(v) => *v,
            X::B(_, v, _, _) => *v,
        }
    }
    /// Pushes every operand occurrence below this node (pending register uses).
    fn collect(&self, out: &mut Vec<u64>) {
        if let X::B(_, _, a, b) = self {
            out.push(a.val());
            out.push(b.val());
            a.collect(out);
            b.collect(out);
        }
    }
}

#[derive(Clone, Copy)]
struct N1 {
    op: u8,
    a: u8,
    b: u8,
}
#[derive(Clone, Copy)]
struct N2 {
    op: u8,
    x: u32,
    c: u8, // 255 => x op x
    xfirst: bool,
}

pub struct Best {
    pub cost: u32,
    pub e: Option<E>,
}
impl Best {
    pub fn new(bound: u32) -> Self {
        Best { cost: bound, e: None }
    }
    #[inline]
    fn offer(&mut self, c: u32, f: impl FnOnce() -> E) {
        if c < self.cost {
            self.cost = c;
            self.e = Some(f());
        }
    }
}

#[inline]
pub fn cost_of(r: u32) -> u32 {
    r >> C_SHIFT
}
#[inline]
fn mkref(c: u32, i: usize) -> u32 {
    (c << C_SHIFT) | i as u32
}

/// Inverse of "v = u (kind) w" for known w; returns u.
#[inline]
fn inv(kind: u8, v: u64, w: u64, lim: u64) -> Option<u64> {
    match kind {
        0 => (v > w).then(|| v - w),
        1 => (v as u128 + w as u128 <= lim as u128).then(|| v + w),
        2 => (w > v).then(|| w - v),
        3 => (w > 1 && v % w == 0).then(|| v / w),
        4 => (w > 1 && v as u128 * w as u128 <= lim as u128).then(|| v * w),
        _ => (v > 1 && w % v == 0 && w / v > 1).then(|| w / v),
    }
}
fn comb(kind: u8, eu: E, ew: E) -> E {
    let (op, l, r) = match kind {
        0 => (ADD, eu, ew),
        1 => (SUB, eu, ew),
        2 => (SUB, ew, eu),
        3 => (MUL, eu, ew),
        4 => (DIV, eu, ew),
        _ => (DIV, ew, eu),
    };
    E::B(op, Box::new(l), Box::new(r))
}

pub struct Lv {
    pub lim: u64,
    pub s: Vec<u64>,
    l1v: Vec<u64>,
    l1: Vec<N1>,
    l2v: Vec<u64>,
    l2: Vec<N2>,
    map: HMap,
    pub sv: Vec<u64>,
    pub sr: Vec<u32>,
}

impl Lv {
    pub fn new(lim: u64) -> Self {
        Lv { lim, s: vec![], l1v: vec![], l1: vec![], l2v: vec![], l2: vec![], map: HMap::new(), sv: vec![], sr: vec![] }
    }

    pub fn build(&mut self, s: &[u64], l2_cap: usize) {
        let lim = self.lim;
        self.s = s.to_vec();
        self.l1v.clear();
        self.l1.clear();
        self.l2v.clear();
        self.l2.clear();
        let n = s.len();
        self.map.reset((n * n * 2 * n * 4).min(l2_cap) + 64);
        for (i, &v) in s.iter().enumerate() {
            self.map.insert(v, mkref(0, i));
        }
        for a in 0..n {
            for b in 0..n {
                for op in 0..4u8 {
                    if (op == ADD || op == MUL) && b < a {
                        continue;
                    }
                    if let Some(v) = apply(op, s[a], s[b], lim) {
                        if self.map.insert(v, mkref(1, self.l1v.len())) {
                            self.l1v.push(v);
                            self.l1.push(N1 { op, a: a as u8, b: b as u8 });
                        }
                    }
                }
            }
        }
        'outer: for xi in 0..self.l1v.len() {
            let x = self.l1v[xi];
            for c in 0..=n {
                let y = if c == n { x } else { s[c] };
                let cc = if c == n { 255u8 } else { c as u8 };
                for op in 0..4u8 {
                    for xfirst in [true, false] {
                        if !xfirst && (op == ADD || op == MUL || c == n) {
                            continue;
                        }
                        if c == n && (op == SUB || op == DIV) {
                            continue;
                        }
                        let r = if xfirst { apply(op, x, y, lim) } else { apply(op, y, x, lim) };
                        if let Some(v) = r {
                            if self.map.insert(v, mkref(2, self.l2v.len())) {
                                self.l2v.push(v);
                                self.l2.push(N2 { op, x: xi as u32, c: cc, xfirst });
                                if self.l2v.len() >= l2_cap {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
        // sorted view of every level value
        let mut all: Vec<(u64, u32)> = Vec::with_capacity(n + self.l1v.len() + self.l2v.len());
        for (i, &v) in s.iter().enumerate() {
            all.push((v, mkref(0, i)));
        }
        for (i, &v) in self.l1v.iter().enumerate() {
            all.push((v, mkref(1, i)));
        }
        for (i, &v) in self.l2v.iter().enumerate() {
            all.push((v, mkref(2, i)));
        }
        all.sort_unstable_by_key(|p| p.0);
        self.sv = all.iter().map(|p| p.0).collect();
        self.sr = all.iter().map(|p| p.1).collect();
    }

    pub fn ref_val(&self, r: u32) -> u64 {
        let i = (r & IDX_MASK) as usize;
        match cost_of(r) {
            0 => self.s[i],
            1 => self.l1v[i],
            _ => self.l2v[i],
        }
    }

    fn ref_x(&self, r: u32) -> X {
        let i = (r & IDX_MASK) as usize;
        match cost_of(r) {
            0 => X::L(self.s[i]),
            1 => {
                let n = self.l1[i];
                X::B(n.op, self.l1v[i], Box::new(X::L(self.s[n.a as usize])), Box::new(X::L(self.s[n.b as usize])))
            }
            _ => {
                let n = self.l2[i];
                let xr = self.ref_x(mkref(1, n.x as usize));
                let y = if n.c == 255 { xr.clone() } else { X::L(self.s[n.c as usize]) };
                let (a, b) = if n.xfirst { (xr, y) } else { (y, xr) };
                X::B(n.op, self.l2v[i], Box::new(a), Box::new(b))
            }
        }
    }

    pub fn resolve(&self, e: &E) -> X {
        match e {
            E::R(r) => self.ref_x(*r),
            E::V(v) => X::L(*v),
            E::B(op, a, b) => {
                let (xa, xb) = (self.resolve(a), self.resolve(b));
                let v = apply(*op, xa.val(), xb.val(), self.lim).expect("resolve: invalid op");
                X::B(*op, v, Box::new(xa), Box::new(xb))
            }
        }
    }

    /// Cheap query: direct, one spine step over registers, sum/difference pairs over all
    /// levels, products/quotients with L1.
    pub fn q_cheap(&self, v: u64, best: &mut Best) {
        let lim = self.lim;
        if let Some(r) = self.map.get(v) {
            best.offer(cost_of(r), || E::R(r));
        }
        if best.cost <= 2 {
            return;
        }
        for (ci, &w) in self.s.iter().enumerate() {
            for kind in 0..6u8 {
                if let Some(u) = inv(kind, v, w, lim) {
                    if let Some(r) = self.map.get(u) {
                        best.offer(cost_of(r) + 1, || comb(kind, E::R(r), E::R(mkref(0, ci))));
                    }
                }
            }
        }
        if best.cost <= 3 {
            return;
        }
        // sums A + B = v
        let sv = &self.sv;
        let sr = &self.sr;
        let hi = sv.partition_point(|&x| x < v);
        if hi > 0 {
            let (mut i, mut j) = (0usize, hi - 1);
            while i <= j {
                let s = sv[i] + sv[j];
                if s == v {
                    let c = cost_of(sr[i]) + cost_of(sr[j]) + 1;
                    let (ri, rj) = (sr[i], sr[j]);
                    best.offer(c, || E::B(ADD, Box::new(E::R(rj)), Box::new(E::R(ri))));
                    i += 1;
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                } else if s < v {
                    i += 1;
                } else {
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                }
            }
        }
        // differences A - B = v
        let mut j = sv.partition_point(|&x| x <= v);
        for i in 0..sv.len() {
            let t = sv[i] as u128 + v as u128;
            if t > lim as u128 {
                break;
            }
            let t = t as u64;
            while j < sv.len() && sv[j] < t {
                j += 1;
            }
            if j == sv.len() {
                break;
            }
            if sv[j] == t {
                let c = cost_of(sr[i]) + cost_of(sr[j]) + 1;
                let (ri, rj) = (sr[i], sr[j]);
                best.offer(c, || E::B(SUB, Box::new(E::R(rj)), Box::new(E::R(ri))));
            }
        }
        // products / quotients with an L1 operand
        for (i, &a) in self.l1v.iter().enumerate() {
            if a > 1 && v % a == 0 {
                if let Some(r) = self.map.get(v / a) {
                    best.offer(cost_of(r) + 2, || E::B(MUL, Box::new(E::R(r)), Box::new(E::R(mkref(1, i)))));
                }
            }
            if a > 1 && (v as u128) * (a as u128) <= lim as u128 {
                if let Some(r) = self.map.get(v * a) {
                    best.offer(cost_of(r) + 2, || E::B(DIV, Box::new(E::R(r)), Box::new(E::R(mkref(1, i)))));
                }
            }
        }
    }

    /// Deep query: cheap query plus one extra spine step over registers before it.
    pub fn q_deep(&self, v: u64, best: &mut Best) {
        self.q_cheap(v, best);
        if best.cost <= 4 {
            return;
        }
        let lim = self.lim;
        for (ci, &w) in self.s.iter().enumerate() {
            for kind in 0..6u8 {
                if let Some(u) = inv(kind, v, w, lim) {
                    let mut sub = Best::new(best.cost.saturating_sub(1));
                    self.q_cheap(u, &mut sub);
                    if let Some(eu) = sub.e {
                        best.offer(sub.cost + 1, || comb(kind, eu, E::R(mkref(0, ci))));
                    }
                }
            }
        }
    }

    /// Fallback: v = A +/- r with A a level value near v, r solved recursively.
    pub fn q_near(&self, v: u64, best: &mut Best, k: usize, depth: u32) {
        let sv = &self.sv;
        let idx = sv.partition_point(|&x| x < v);
        let mut cands: Vec<usize> = vec![];
        for d in 1..=k {
            if idx >= d {
                cands.push(idx - d);
            }
            if idx + d - 1 < sv.len() {
                cands.push(idx + d - 1);
            }
        }
        for ci in cands {
            let a = sv[ci];
            let ra = self.sr[ci];
            let ca = cost_of(ra);
            if a == v || ca + 2 > best.cost {
                continue;
            }
            let (r, kind) = if a < v { (v - a, 0u8) } else { (a - v, 2u8) };
            if a > v && r >= v {
                continue;
            }
            let mut sub = Best::new(best.cost - ca - 1);
            self.q_cheap(r, &mut sub);
            if depth > 0 {
                self.q_near(r, &mut sub, k, depth - 1);
            }
            if let Some(er) = sub.e {
                // kind 0: v = r + a ; kind 2: v = a - r
                best.offer(sub.cost + ca + 1, || comb(kind, er, E::R(ra)));
            }
        }
    }

    /// v = u (op) w with w a register (cost 0) or, when `use_l1`, an L1 value (cost 1); u looked up.
    pub fn q_one(&self, v: u64, use_l1: bool, best: &mut Best) {
        let lim = self.lim;
        if let Some(r) = self.map.get(v) {
            best.offer(cost_of(r), || E::R(r));
        }
        if best.cost <= 2 {
            return;
        }
        for (ci, &w) in self.s.iter().enumerate() {
            for kind in 0..6u8 {
                if let Some(u) = inv(kind, v, w, lim) {
                    if let Some(r) = self.map.get(u) {
                        best.offer(cost_of(r) + 1, || comb(kind, E::R(r), E::R(mkref(0, ci))));
                    }
                }
            }
        }
        if !use_l1 || best.cost <= 3 {
            return;
        }
        for (i, &w) in self.l1v.iter().enumerate() {
            for kind in 0..6u8 {
                if let Some(u) = inv(kind, v, w, lim) {
                    if let Some(r) = self.map.get(u) {
                        best.offer(cost_of(r) + 2, || comb(kind, E::R(r), E::R(mkref(1, i))));
                    }
                }
            }
        }
    }

    #[inline]
    fn lb(&self, v: u64) -> u32 {
        self.map.get(v).map(cost_of).unwrap_or(3)
    }

    /// Recursive sub-query used inside Horner steps.
    fn sub(&self, v: u64, depth: u32, bound: u32, p: &Params) -> Option<(u32, E)> {
        let mut b = Best::new(bound);
        self.q_one(v, p.sub_l1 > 0, &mut b);
        if depth > 0 && b.cost > 3 {
            self.q_horner(v, depth, false, &mut b, p);
        }
        b.e.map(|e| (b.cost, e))
    }

    /// Horner / radix step: v = Y*X + Z or v = Y*X - Z with multiplier X from the registers
    /// (and from L1 when `use_l1`), Y and Z solved by lookup or recursion.
    pub fn q_horner(&self, v: u64, depth: u32, use_l1: bool, best: &mut Best, p: &Params) {
        let lim = self.lim;
        let n0 = self.s.len();
        let nm = if use_l1 { n0 + self.l1v.len() } else { n0 };
        for mi in 0..nm {
            let (x, rx, cx) = if mi < n0 { (self.s[mi], mkref(0, mi), 0) } else { (self.l1v[mi - n0], mkref(1, mi - n0), 1) };
            if x < 2 || x > v / 2 || cx + 2 >= best.cost {
                continue;
            }
            let depth = if cx > 0 { depth.saturating_sub(p.l1_pen) } else { depth };
            let q = v / x;
            let r = v % x;
            for k in 0..p.shifts as u64 {
                // + side: Y = q - k, Z = r + k x ; - side: Y = q + 1 + k, Z = (k+1) x - r
                for side in 0..2 {
                    let (y, z, op) = if side == 0 {
                        if q < 2 + k {
                            continue;
                        }
                        (q - k, r + k * x, ADD)
                    } else {
                        let y = q + 1 + k;
                        if (y as u128) * (x as u128) > lim as u128 || r == 0 && k == 0 {
                            continue;
                        }
                        (y, (k + 1) * x - r, SUB)
                    };
                    if z == 0 {
                        let base = cx + 1;
                        if base + self.lb(y) >= best.cost {
                            continue;
                        }
                        let bound = best.cost - base;
                        if let Some((cy, ey)) = self.sub(y, depth.saturating_sub(1), bound, p) {
                            best.offer(base + cy, || E::B(MUL, Box::new(ey), Box::new(E::R(rx))));
                        }
                        continue;
                    }
                    let base = cx + 2;
                    let (ly, lz) = (self.lb(y), self.lb(z));
                    if base + ly + lz >= best.cost {
                        continue;
                    }
                    if depth == 0 && (ly == 3 || lz == 3) {
                        // only exact lookups at depth 0
                        let mut by = Best::new(best.cost - base - lz.min(2));
                        if ly == 3 {
                            self.q_one(y, p.sub_l1 > 0, &mut by);
                        } else {
                            by.cost = ly;
                            by.e = Some(E::R(self.map.get(y).unwrap()));
                        }
                        if by.e.is_none() {
                            continue;
                        }
                        let mut bz = Best::new(best.cost - base - by.cost);
                        self.q_one(z, p.sub_l1 > 0, &mut bz);
                        if let (Some(ey), Some(ez)) = (by.e, bz.e) {
                            let c = base + by.cost + bz.cost;
                            best.offer(c, || E::B(op, Box::new(E::B(MUL, Box::new(ey), Box::new(E::R(rx)))), Box::new(ez)));
                        }
                        continue;
                    }
                    let Some((cy, ey)) = self.sub(y, depth.saturating_sub(1), best.cost - base - lz, p) else { continue };
                    if base + cy + lz >= best.cost {
                        continue;
                    }
                    let Some((cz, ez)) = self.sub(z, depth.saturating_sub(1), best.cost - base - cy, p) else { continue };
                    best.offer(base + cy + cz, || E::B(op, Box::new(E::B(MUL, Box::new(ey), Box::new(E::R(rx)))), Box::new(ez)));
                }
            }
        }
    }

    /// v = A + B or v = A - B over all level values (two-pointer on the sorted array).
    pub fn q_twosum(&self, v: u64, best: &mut Best) {
        let lim = self.lim;
        let sv = &self.sv;
        let sr = &self.sr;
        let hi = sv.partition_point(|&x| x < v);
        if hi > 0 {
            let (mut i, mut j) = (0usize, hi - 1);
            while i <= j {
                let s = sv[i] + sv[j];
                if s == v {
                    let c = cost_of(sr[i]) + cost_of(sr[j]) + 1;
                    let (ri, rj) = (sr[i], sr[j]);
                    best.offer(c, || E::B(ADD, Box::new(E::R(rj)), Box::new(E::R(ri))));
                    i += 1;
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                } else if s < v {
                    i += 1;
                } else {
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                }
            }
        }
        let mut j = sv.partition_point(|&x| x <= v);
        for i in 0..sv.len() {
            let t = sv[i] as u128 + v as u128;
            if t > lim as u128 {
                break;
            }
            let t = t as u64;
            while j < sv.len() && sv[j] < t {
                j += 1;
            }
            if j == sv.len() {
                break;
            }
            if sv[j] == t {
                let c = cost_of(sr[i]) + cost_of(sr[j]) + 1;
                let (ri, rj) = (sr[i], sr[j]);
                best.offer(c, || E::B(SUB, Box::new(E::R(rj)), Box::new(E::R(ri))));
            }
        }
    }

    /// Range-scan Horner: v = X*Y + Z or X*Y - Z with X in S (or L1), Y any level value in the
    /// window [(v - zmax)/X, (v + zmax)/X] of the sorted array, Z looked up in the map.
    pub fn q_scan(&self, v: u64, use_l1: bool, best: &mut Best, p: &Params) {
        let lim = self.lim as u128;
        let zmax: u64 = 1u64 << p.zbits.min(62);
        let n0 = self.s.len();
        let nm = if use_l1 { n0 + self.l1v.len() } else { n0 };
        let sv = &self.sv;
        let sr = &self.sr;
        for mi in 0..nm {
            let (x, rx, cx) = if mi < n0 { (self.s[mi], mkref(0, mi), 0) } else { (self.l1v[mi - n0], mkref(1, mi - n0), 1) };
            if x < 2 || x > v || cx + 3 >= best.cost {
                continue;
            }
            let lo_y = v.saturating_sub(zmax) / x;
            let hi_y = ((v as u128 + zmax as u128) / x as u128).min(lim / x as u128) as u64;
            let mut i = sv.partition_point(|&y| y < lo_y.max(2));
            let mut cnt = 0usize;
            while i < sv.len() && sv[i] <= hi_y && cnt < p.scan_cap {
                cnt += 1;
                let y = sv[i];
                let ry = sr[i];
                i += 1;
                let cy = cost_of(ry);
                if cx + cy + 2 >= best.cost {
                    continue;
                }
                let xy = x as u128 * y as u128;
                if xy > lim {
                    break;
                }
                let xy = xy as u64;
                let (z, op) = if xy < v { (v - xy, ADD) } else if xy > v { (xy - v, SUB) } else { (0, MUL) };
                let mul = || E::B(MUL, Box::new(E::R(ry)), Box::new(E::R(rx)));
                if z == 0 {
                    best.offer(cx + cy + 1, mul);
                    continue;
                }
                if let Some(rz) = self.map.get(z) {
                    best.offer(cx + cy + cost_of(rz) + 2, || E::B(op, Box::new(mul()), Box::new(E::R(rz))));
                }
            }
        }
    }

    /// Full query used by the Horner driver.
    pub fn q_full(&self, v: u64, depth: u32, deep: bool, best: &mut Best, p: &Params) {
        self.q_one(v, true, best);
        if best.cost > 3 && p.zbits > 0 {
            self.q_scan(v, p.scan_l1 > 0, best, p);
        }
        if best.cost > 3 {
            self.q_horner(v, depth, true, best, p);
        }
        if deep && best.cost > 4 {
            self.q_twosum(v, best);
        }
        if deep && best.cost > 5 && p.near_k > 0 {
            self.q_near(v, best, p.near_k, p.near_depth);
        }
    }

    /// Greedy Horner chain: repeatedly peel v = Y*X +/- Z (X from S or L1, Z a cheap lookup)
    /// choosing the step with the lowest cost per removed bit, until Y is solvable directly.
    pub fn q_chain(&self, v: u64, p: &Params) -> Option<(u32, E)> {
        let mut b = Best::new(INF);
        self.q_one(v, true, &mut b);
        if b.cost > 3 {
            self.q_horner(v, 0, true, &mut b, p);
        }
        let lim = self.lim;
        let n0 = self.s.len();
        // best greedy step: (score, step_cost, y, x_ref, z_expr, op)
        let mut step: Option<(f64, u32, u64, u32, Option<E>, u8)> = None;
        for mi in 0..n0 + self.l1v.len() {
            let (x, rx, cx) = if mi < n0 { (self.s[mi], mkref(0, mi), 0) } else { (self.l1v[mi - n0], mkref(1, mi - n0), 1) };
            if x < 2 || x > v / 2 {
                continue;
            }
            let q = v / x;
            let r = v % x;
            for k in 0..p.chain_shifts as u64 {
                for side in 0..2 {
                    let (y, z, op) = if side == 0 {
                        if q < 2 + k {
                            continue;
                        }
                        (q - k, r + k * x, ADD)
                    } else {
                        let y = q + 1 + k;
                        if (y as u128) * (x as u128) > lim as u128 || r == 0 && k == 0 {
                            continue;
                        }
                        (y, (k + 1) * x - r, SUB)
                    };
                    let (sc, ez) = if z == 0 {
                        (cx + 1, None)
                    } else {
                        match self.map.get(z) {
                            Some(rz) => (cx + 2 + cost_of(rz), Some(E::R(rz))),
                            None => continue,
                        }
                    };
                    // finishing move: Y itself is a lookup
                    if let Some(ry) = self.map.get(y) {
                        let c = sc + cost_of(ry);
                        if c < b.cost {
                            let inner = E::B(MUL, Box::new(E::R(ry)), Box::new(E::R(rx)));
                            b.cost = c;
                            b.e = Some(match &ez {
                                None => inner,
                                Some(ez) => E::B(op, Box::new(inner), Box::new(ez.clone())),
                            });
                        }
                    }
                    let gain = (v as f64 / y as f64).log2();
                    let score = sc as f64 / gain;
                    if step.as_ref().map_or(true, |s| score < s.0) {
                        step = Some((score, sc, y, rx, ez, op));
                    }
                }
            }
        }
        if b.e.is_some() {
            return Some((b.cost, b.e.unwrap()));
        }
        let (_, sc, y, rx, ez, op) = step?;
        let (cy, ey) = self.q_chain(y, p)?;
        let inner = E::B(MUL, Box::new(ey), Box::new(E::R(rx)));
        let e = match ez {
            None => inner,
            Some(ez) => E::B(op, Box::new(inner), Box::new(ez)),
        };
        Some((sc + cy, e))
    }

    /// Guaranteed fallback: binary method from 1.
    pub fn binary(&self, v: u64) -> (u32, E) {
        // caller guarantees 1 is in a register
        let (mut e, mut cost) = (E::V(1), 0u32);
        let mut cur = 1u64;
        let nb = 64 - v.leading_zeros();
        for b in (0..nb - 1).rev() {
            e = E::B(ADD, Box::new(e), Box::new(E::V(cur)));
            cur *= 2;
            cost += 1;
            if (v >> b) & 1 == 1 {
                e = E::B(ADD, Box::new(e), Box::new(E::V(1)));
                cur += 1;
                cost += 1;
            }
        }
        (cost, e)
    }
}

// ---------------------------------------------------------------- machine
fn unpin(p: &mut Vec<u64>, v: u64) {
    if let Some(i) = p.iter().position(|&x| x == v) {
        p.swap_remove(i);
    }
}

pub struct Mach {
    pub lim: u64,
    pub reg: [u64; NREG],
    last: [u64; NREG],
    clock: u64,
    pub prog: Vec<Ins>,
    pub written: Vec<u64>,
    /// eviction policy: protect up to small_keep registers holding values < 2^small_bits
    pub small_bits: u32,
    pub small_keep: usize,
    pub keep_targets: bool,
    pub targets: HashSet<u64>,
}

impl Mach {
    pub fn new(start: &[u64], lim: u64) -> Self {
        let mut reg = [0u64; NREG];
        for (i, &v) in start.iter().enumerate() {
            reg[i] = v;
        }
        Mach { lim, reg, last: [0; NREG], clock: 0, prog: vec![], written: vec![], small_bits: 0, small_keep: 0, keep_targets: false, targets: HashSet::new() }
    }
    fn find(&self, v: u64) -> Option<usize> {
        self.reg.iter().position(|&x| x == v)
    }
    fn touch(&mut self, r: usize) {
        self.clock += 1;
        self.last[r] = self.clock;
    }
    fn alloc(&self, pinned: &[u64]) -> usize {
        if let Some(r) = self.reg.iter().position(|&x| x == 0) {
            return r;
        }
        if self.small_bits > 0 {
            let thr = 1u64 << self.small_bits;
            let nsmall = self.reg.iter().filter(|&&x| x < thr).count();
            if nsmall <= self.small_keep {
                // big values: evict non-targets before targets when keep_targets is set
                if let Some(r) = (0..NREG)
                    .filter(|&r| self.reg[r] >= thr && !pinned.contains(&self.reg[r]))
                    .min_by_key(|&r| (self.keep_targets && self.targets.contains(&self.reg[r]), self.last[r]))
                {
                    return r;
                }
            }
        }
        (0..NREG)
            .filter(|&r| !pinned.contains(&self.reg[r]))
            .min_by_key(|&r| self.last[r])
            .expect("no evictable register")
    }
    fn emit_rec(&mut self, x: &X, pinned: &mut Vec<u64>) -> usize {
        match x {
            X::L(v) => {
                let r = self.find(*v).unwrap_or_else(|| panic!("leaf {v} not in registers {:?} prog {}", self.reg, self.prog.len()));
                self.touch(r);
                r
            }
            X::B(op, v, a, b) => {
                if let Some(r) = self.find(*v) {
                    self.touch(r);
                    let mut sub = vec![];
                    x.collect(&mut sub);
                    for u in sub {
                        unpin(pinned, u);
                    }
                    return r;
                }
                let ra = self.emit_rec(a, pinned);
                let rb = self.emit_rec(b, pinned);
                unpin(pinned, a.val());
                unpin(pinned, b.val());
                assert_eq!(self.reg[ra], a.val());
                assert_eq!(self.reg[rb], b.val());
                let d = self.alloc(pinned);
                assert_eq!(apply(*op, self.reg[ra], self.reg[rb], self.lim), Some(*v));
                self.reg[d] = *v;
                self.prog.push(Ins { op: *op, i: ra as u8, j: rb as u8, d: d as u8 });
                self.written.push(*v);
                self.touch(ra);
                self.touch(rb);
                self.touch(d);
                d
            }
        }
    }
    pub fn emit(&mut self, x: &X) {
        let mut pinned = vec![];
        x.collect(&mut pinned);
        self.emit_rec(x, &mut pinned);
    }
    pub fn values(&self) -> Vec<u64> {
        let mut seen = HashSet::new();
        self.reg.iter().copied().filter(|&v| v != 0 && seen.insert(v)).collect()
    }
}

// ---------------------------------------------------------------- basis phase
/// Number of distinct values below `thr` reachable in one op from `vals`.
fn small_cover(vals: &[u64], thr: u64, lim: u64) -> usize {
    let mut seen: HashSet<u64> = HashSet::new();
    for &a in vals {
        if a < thr {
            seen.insert(a);
        }
        for &b in vals {
            for op in 0..4u8 {
                if let Some(v) = apply(op, a, b, lim) {
                    if v < thr {
                        seen.insert(v);
                    }
                }
            }
        }
    }
    seen.len()
}

/// Greedily grows the register file with small values (one op each) that maximise the
/// one-op coverage of [1, 2^small_bits), until `basis_n` distinct values are held.
fn build_basis(m: &mut Mach, p: &Params) {
    let lim = m.lim;
    let thr = 1u64 << p.small_bits.max(4);
    loop {
        let vals = m.values();
        if vals.len() >= p.basis_n || vals.len() >= NREG - 8 {
            return;
        }
        let base = small_cover(&vals, thr, lim);
        let mut cands: Vec<(u64, usize, usize, u8)> = vec![];
        let have: HashSet<u64> = vals.iter().copied().collect();
        for (i, &a) in vals.iter().enumerate() {
            for (j, &b) in vals.iter().enumerate() {
                for op in 0..4u8 {
                    if let Some(v) = apply(op, a, b, lim) {
                        if v >= 2 && v < thr && !have.contains(&v) && !cands.iter().any(|c| c.0 == v) {
                            cands.push((v, i, j, op));
                        }
                    }
                }
            }
        }
        let mut best: Option<(usize, (u64, usize, usize, u8))> = None;
        for c in cands {
            let mut nv = vals.clone();
            nv.push(c.0);
            let g = small_cover(&nv, thr, lim);
            if best.map_or(true, |b| g > b.0) {
                best = Some((g, c));
            }
        }
        let Some((g, (v, i, j, op))) = best else { return };
        if g <= base {
            return;
        }
        m.emit(&X::B(op, v, Box::new(X::L(vals[i])), Box::new(X::L(vals[j]))));
    }
}

// ---------------------------------------------------------------- driver
pub fn solve(start: &[u64], targets: &[u64], lim: u64, p: &Params) -> Vec<Ins> {
    use std::time::Instant;
    let timing = std::env::var("BH_TIME").is_ok();
    let debug = std::env::var("BH_DEBUG").is_ok();
    let mut tm = [0f64; 4]; // build, scan, deep, emit+chain
    let mut m = Mach::new(start, lim);
    m.small_bits = p.small_bits;
    m.small_keep = p.small_keep;
    m.keep_targets = p.keep_targets > 0;
    m.targets = targets.iter().copied().collect();
    let mut todo: Vec<u64> = {
        let st: HashSet<u64> = start.iter().copied().collect();
        let mut seen = HashSet::new();
        targets.iter().copied().filter(|t| !st.contains(t) && seen.insert(*t)).collect()
    };
    if p.basis_n > 0 {
        build_basis(&mut m, p);
        let got: HashSet<u64> = m.written.iter().copied().collect();
        todo.retain(|v| !got.contains(v));
    }
    // stale cost estimates for lazy re-evaluation
    let mut est: std::collections::HashMap<u64, u32> = todo.iter().map(|&t| (t, 0)).collect();
    let key = |c: u32, t: u64| (c, if p.order == 0 { t } else { u64::MAX - t });
    let mut lv = Lv::new(lim);
    while !todo.is_empty() {
        let t0 = Instant::now();
        let s = m.values();
        lv.build(&s, p.l2_cap);
        let t1 = Instant::now();
        // branch-and-bound scan in stale-estimate order: each query only needs to reach the
        // incumbent cost (ties kept); misses record the bound as a lower-bound estimate.
        let mut order: Vec<u64> = todo.clone();
        order.sort_by_key(|&t| key(est[&t], t));
        let mut scored: Vec<(u32, u64, Option<E>)> = vec![];
        let mut inc = INF;
        for &t in &order {
            let bound = if p.bnb > 0 { inc.saturating_add(1).min(INF) } else { INF };
            let mut b = Best::new(bound);
            if p.algo == 0 {
                lv.q_cheap(t, &mut b);
            } else {
                lv.q_full(t, p.depth_scan, false, &mut b, p);
            }
            if b.e.is_some() {
                inc = inc.min(b.cost);
                est.insert(t, b.cost);
            } else {
                est.insert(t, bound);
                b.cost = bound;
            }
            scored.push((b.cost, t, b.e));
        }
        scored.sort_by_key(|x| key(x.0, x.1));
        let t2 = Instant::now();
        if scored[0].0 >= p.deep_from {
            let mut inc_c = scored[0].0;
            for k in 0..p.deep_k.min(scored.len()) {
                let t = scored[k].1;
                let bound = if p.bnb > 0 { inc_c.min(scored[k].0) } else { scored[k].0 };
                let mut b = Best::new(bound);
                if p.algo == 0 {
                    lv.q_deep(t, &mut b);
                    lv.q_near(t, &mut b, p.near_k, p.near_depth);
                } else {
                    lv.q_full(t, p.depth_deep, true, &mut b, p);
                }
                if b.e.is_some() {
                    scored[k].0 = b.cost;
                    scored[k].2 = b.e;
                    inc_c = inc_c.min(b.cost);
                    est.insert(t, b.cost);
                }
            }
            // entries without an expression cannot be chosen unless nothing has one
            scored.sort_by_key(|x| (x.2.is_none(), key(x.0, x.1)));
        }
        let t3 = Instant::now();
        let (c0, t, e) = scored.swap_remove(0);
        if debug {
            eprintln!("step nregs={} t={} bits={} cost={} found={} prog={}", s.len(), t, 64 - t.leading_zeros(), c0, e.is_some(), m.prog.len());
        }
        let e = match e {
            Some(e) => e,
            None => match if p.chain > 0 { lv.q_chain(t, p) } else { None } {
                Some((_, e)) => e,
                None => {
                    if !m.reg.contains(&1) {
                        let s0 = s[0];
                        m.emit(&X::B(DIV, 1, Box::new(X::L(s0)), Box::new(X::L(s0))));
                    }
                    lv.binary(t).1
                }
            },
        };
        let x = lv.resolve(&e);
        assert_eq!(x.val(), t);
        let before = m.written.len();
        m.emit(&x);
        let got: HashSet<u64> = m.written[before..].iter().copied().collect();
        todo.retain(|v| !got.contains(v) && *v != t);
        let t4 = Instant::now();
        for (k, (a, b)) in [(t0, t1), (t1, t2), (t2, t3), (t3, t4)].iter().enumerate() {
            tm[k] += (*b - *a).as_secs_f64();
        }
    }
    if timing {
        eprintln!("time build={:.2} scan={:.2} deep={:.2} emit={:.2} ops={}", tm[0], tm[1], tm[2], tm[3], m.prog.len());
    }
    m.prog
}

// ---------------------------------------------------------------- dead-code elimination
/// Removes instructions whose result is never read before being overwritten and that are not
/// the first producer of a target. One backward liveness pass suffices because removing a dead
/// instruction never changes the value any kept instruction reads.
pub fn dce(prog: &[Ins], start: &[u64], targets: &[u64], lim: u64) -> Vec<Ins> {
    let mut reg = [0u64; NREG];
    for (i, &v) in start.iter().enumerate() {
        reg[i] = v;
    }
    let mut need: HashSet<u64> = targets.iter().copied().collect();
    for v in start {
        need.remove(v);
    }
    let mut first = vec![false; prog.len()];
    for (k, ins) in prog.iter().enumerate() {
        let v = apply(ins.op, reg[ins.i as usize], reg[ins.j as usize], lim).expect("dce: invalid program");
        reg[ins.d as usize] = v;
        if need.remove(&v) {
            first[k] = true;
        }
    }
    let mut live = [false; NREG];
    let mut keep = vec![false; prog.len()];
    for k in (0..prog.len()).rev() {
        let ins = prog[k];
        let d = ins.d as usize;
        if live[d] || first[k] {
            keep[k] = true;
            live[d] = false;
            live[ins.i as usize] = true;
            live[ins.j as usize] = true;
        }
    }
    prog.iter().zip(keep).filter(|(_, k)| *k).map(|(i, _)| *i).collect()
}
