//! Forward levels: every value reachable from the live register pool in at most k instructions,
//! with one derivation each. Memory is bounded by an entry cap fixed at construction.

pub const ADD: u8 = 0;
pub const SUB: u8 = 1;
pub const MUL: u8 = 2;
pub const DIV: u8 = 3;
pub const NONE: u32 = u32::MAX;

/// One reachable value. `a` and `b` are entry ids (for level 0, `a` is the register index).
/// The value is `ents[a].v op ents[b].v`, in that order.
#[derive(Clone, Copy)]
pub struct Ent {
    pub v: u64,
    pub a: u32,
    pub b: u32,
    pub op: u8,
    pub c: u8,
    /// Tie-break weight: total bit length of the new values this derivation creates.
    pub w: u16,
}

/// Scores are `cost * W + weight`: cost dominates, the weight breaks ties.
pub const W: u32 = 1 << 16;

#[inline]
pub fn bits(v: u64) -> u32 {
    64 - v.leading_zeros()
}

const BLOOM_BITS: u32 = 24;

/// Open-addressing map value -> entry id, with a Bloom-style bitmap for fast negatives.
pub struct Tab {
    keys: Vec<u64>,
    vals: Vec<u32>,
    shift: u32,
    mask: usize,
    bloom: Vec<u64>,
    pub len: usize,
}

impl Tab {
    pub fn new(bits: u32) -> Tab {
        Tab {
            keys: vec![0; 1 << bits],
            vals: vec![0; 1 << bits],
            shift: 64 - bits,
            mask: (1 << bits) - 1,
            bloom: vec![0; 1 << (BLOOM_BITS - 6)],
            len: 0,
        }
    }
    pub fn capacity(&self) -> usize {
        self.keys.len()
    }
    pub fn clear(&mut self) {
        self.keys.iter_mut().for_each(|k| *k = 0);
        self.bloom.iter_mut().for_each(|k| *k = 0);
        self.len = 0;
    }
    #[inline]
    fn h(v: u64) -> u64 {
        v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    pub fn get(&self, v: u64) -> u32 {
        let h = Self::h(v);
        let bi = ((h >> 18) & ((1 << BLOOM_BITS) - 1)) as usize;
        if (self.bloom[bi >> 6] >> (bi & 63)) & 1 == 0 {
            return NONE;
        }
        let mut s = (h >> self.shift) as usize;
        loop {
            let k = self.keys[s];
            if k == v {
                return self.vals[s];
            }
            if k == 0 {
                return NONE;
            }
            s = (s + 1) & self.mask;
        }
    }
    /// Insert when absent. Returns NONE when the value was new, else the id it already has.
    #[inline]
    pub fn insert(&mut self, v: u64, id: u32) -> u32 {
        let h = Self::h(v);
        let mut s = (h >> self.shift) as usize;
        loop {
            let k = self.keys[s];
            if k == v {
                return self.vals[s];
            }
            if k == 0 {
                self.keys[s] = v;
                self.vals[s] = id;
                let bi = ((h >> 18) & ((1 << BLOOM_BITS) - 1)) as usize;
                self.bloom[bi >> 6] |= 1 << (bi & 63);
                self.len += 1;
                return NONE;
            }
            s = (s + 1) & self.mask;
        }
    }
}

pub struct Levels {
    pub limit: u64,
    pub ents: Vec<Ent>,
    /// lv[k] is the first entry id of level k; lv[kmax + 1] == ents.len().
    pub lv: Vec<usize>,
    pub tab: Tab,
    /// All entries sorted by value: values, entry ids and costs.
    pub sv: Vec<u64>,
    pub sid: Vec<u32>,
    /// Score (cost * W + weight) of each sorted entry.
    pub ss: Vec<u32>,
    /// Weight multiplier (0 disables the tie-break weights).
    pub wmul: u32,
    /// Order in which a level that does not fit the cap is filled (see build).
    pub trunc_mode: u32,
    /// Optional tie-break weight of each pool value (same order as the pool passed to build).
    pub w0: Vec<u16>,
    /// Number of levels that are complete (levels above it were truncated by the cap).
    pub full: usize,
    cap: usize,
    scratch: Vec<(u64, u32)>,
    scratch2: Vec<(u64, u32)>,
}

impl Levels {
    /// `cap` is the maximum number of entries; the table is sized for it once.
    pub fn new(cap: usize) -> Levels {
        let mut bits = 10;
        while (1usize << bits) * 7 / 10 < cap {
            bits += 1;
        }
        Levels {
            limit: 0,
            ents: Vec::with_capacity(cap + 16),
            lv: Vec::new(),
            tab: Tab::new(bits),
            sv: Vec::new(),
            sid: Vec::new(),
            ss: Vec::new(),
            wmul: 1,
            trunc_mode: 0,
            w0: Vec::new(),
            full: 0,
            cap,
            scratch: Vec::new(),
            scratch2: Vec::new(),
        }
    }

    pub fn kmax(&self) -> usize {
        self.lv.len() - 2
    }
    #[inline]
    pub fn level(&self, k: usize) -> std::ops::Range<usize> {
        self.lv[k]..self.lv[k + 1]
    }
    #[inline]
    pub fn get(&self, v: u64) -> u32 {
        self.tab.get(v)
    }
    #[inline]
    pub fn score(&self, id: u32) -> u32 {
        let e = &self.ents[id as usize];
        e.c as u32 * W + e.w as u32
    }

    #[inline]
    fn push(&mut self, v: u64, op: u8, a: u32, b: u32, c: u8) {
        if self.ents.len() >= self.cap {
            return;
        }
        let id = self.ents.len() as u32;
        let old = self.tab.insert(v, id);
        if old == NONE {
            let w = if c == 0 {
                self.w0.get(id as usize).copied().unwrap_or(0)
            } else {
                let wa = self.ents[a as usize].w as u32;
                let wb = if a == b { 0 } else { self.ents[b as usize].w as u32 };
                (wa + wb + bits(v) * self.wmul).min(u16::MAX as u32) as u16
            };
            self.ents.push(Ent { v, a, b, op, c, w });
        }
    }

    #[inline]
    fn gen(&mut self, xi: usize, yi: usize, c: u8) {
        let x = self.ents[xi].v;
        let y = self.ents[yi].v;
        let lim = self.limit;
        let (xi, yi) = (xi as u32, yi as u32);
        let s = x + y; // both <= 1e18, no overflow in u64
        if s <= lim {
            self.push(s, ADD, xi, yi, c);
        }
        let p = (x as u128) * (y as u128);
        if p <= lim as u128 {
            self.push(p as u64, MUL, xi, yi, c);
        }
        if x > y {
            self.push(x - y, SUB, xi, yi, c);
            if x % y == 0 {
                self.push(x / y, DIV, xi, yi, c);
            }
        } else if y > x {
            self.push(y - x, SUB, yi, xi, c);
            if y % x == 0 {
                self.push(y / x, DIV, yi, xi, c);
            }
        } else {
            self.push(1, DIV, xi, yi, c);
        }
    }

    /// Rebuild from the pool (distinct register values with their register index).
    /// Builds complete levels while the estimated size fits the cap; `max_level` bounds the depth.
    /// One more level is filled until the cap is hit when its estimated size is at most
    /// `partial_ratio` times the remaining room (0 disables truncated levels).
    pub fn build(&mut self, pool: &[(u64, u32)], limit: u64, max_level: usize, partial_ratio: f64) {
        self.limit = limit;
        self.ents.clear();
        self.tab.clear();
        self.lv.clear();
        self.lv.push(0);
        for &(v, r) in pool {
            self.push(v, 0, r, 0, 0);
        }
        self.lv.push(self.ents.len());
        self.full = 0;
        let mut k = 1;
        while k <= max_level {
            // Estimate the size of level k.
            let mut est = 0f64;
            for j in 0..k {
                let i = k - 1 - j;
                if i < j {
                    break;
                }
                let (ni, nj) = (self.level(i).len() as f64, self.level(j).len() as f64);
                est += if i == j { ni * nj * 1.4 } else { ni * nj * 2.8 };
            }
            let room = self.cap.saturating_sub(self.ents.len()) as f64;
            let fits = est <= room;
            if !fits && k > 1 && est > room * partial_ratio {
                break;
            }
            let c = k as u8;
            // Doubling and squaring of level k-1 values cost one instruction more.
            if k >= 2 {
                for xi in self.level(k - 1) {
                    self.gen_self(xi, c);
                }
            }
            // Balanced pairs first (they are the smaller sets), then chains.
            for j in (0..k).rev() {
                let i = k - 1 - j;
                if i < j {
                    continue;
                }
                let (ri, rj) = (self.level(i), self.level(j));
                if i == j {
                    for xi in ri.clone() {
                        for yi in rj.start..=xi {
                            if i != 0 && yi == xi {
                                continue;
                            }
                            self.gen(xi, yi, c);
                        }
                        if self.ents.len() >= self.cap {
                            break;
                        }
                    }
                } else {
                    if !fits && self.trunc_mode == 1 {
                        // Truncated level: smallest values of the larger set first, each joined
                        // with every value of the smaller set.
                        let mut xs: Vec<usize> = ri.clone().collect();
                        xs.sort_unstable_by_key(|&i| self.ents[i].v);
                        for xi in xs {
                            for yi in rj.clone() {
                                self.gen(xi, yi, c);
                            }
                            if self.ents.len() >= self.cap {
                                break;
                            }
                        }
                    } else {
                        // Outer loop over the smaller set, so a truncated level keeps every x.
                        for yi in rj.clone() {
                            for xi in ri.clone() {
                                self.gen(xi, yi, c);
                            }
                            if self.ents.len() >= self.cap {
                                break;
                            }
                        }
                    }
                }
            }
            let added = self.ents.len() - self.lv[k];
            self.lv.push(self.ents.len());
            if !fits || self.ents.len() >= self.cap {
                break;
            }
            self.full = k;
            if added == 0 {
                break;
            }
            k += 1;
        }
        self.sort();
    }

    #[inline]
    fn gen_self(&mut self, xi: usize, c: u8) {
        let x = self.ents[xi].v;
        let lim = self.limit;
        if x + x <= lim {
            self.push(x + x, ADD, xi as u32, xi as u32, c);
        }
        let p = (x as u128) * (x as u128);
        if p <= lim as u128 {
            self.push(p as u64, MUL, xi as u32, xi as u32, c);
        }
    }

    fn sort(&mut self) {
        let n = self.ents.len();
        self.scratch.clear();
        self.scratch.extend(self.ents.iter().enumerate().map(|(i, e)| (e.v, i as u32)));
        // LSD radix sort on 16-bit digits, skipping constant digits.
        let maxv = self.scratch.iter().map(|x| x.0).max().unwrap_or(0);
        self.scratch2.clear();
        self.scratch2.resize(n, (0, 0));
        let mut shift = 0;
        let mut cnt = vec![0usize; 1 << 16];
        while shift < 64 && (maxv >> shift) != 0 {
            cnt.iter_mut().for_each(|c| *c = 0);
            for x in &self.scratch {
                cnt[((x.0 >> shift) & 0xFFFF) as usize] += 1;
            }
            let mut sum = 0;
            for c in cnt.iter_mut() {
                let t = *c;
                *c = sum;
                sum += t;
            }
            for x in &self.scratch {
                let d = ((x.0 >> shift) & 0xFFFF) as usize;
                self.scratch2[cnt[d]] = *x;
                cnt[d] += 1;
            }
            std::mem::swap(&mut self.scratch, &mut self.scratch2);
            shift += 16;
        }
        self.sv.clear();
        self.sid.clear();
        self.ss.clear();
        for &(v, id) in &self.scratch {
            self.sv.push(v);
            self.sid.push(id);
            let e = &self.ents[id as usize];
            self.ss.push(e.c as u32 * W + e.w as u32);
        }
    }

    /// First sorted index whose value is >= v.
    #[inline]
    pub fn lower_bound(&self, v: u64) -> usize {
        self.sv.partition_point(|&x| x < v)
    }
}
