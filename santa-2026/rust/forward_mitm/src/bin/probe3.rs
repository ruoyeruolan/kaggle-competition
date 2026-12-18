//! Probe 3: F = all values reachable from the start values within K ops (exhaustive DFS, min cost),
//! then per target the best of: t in F; t = u op v (u, v in F); t = u*v +- r (u, v, r in F).
//! Costs ignore sharing (upper bounds). Line 4: "k=4 cap=20000000".
use std::collections::HashMap;
use std::io::{self, Read};

struct En {
    lim: u64,
    vals: Vec<u64>,
    best: HashMap<u64, u8>,
    k: usize,
    n0: usize,
    nodes: u64,
}

impl En {
    fn go(&mut self, prev: (usize, usize, u8)) {
        self.nodes += 1;
        let created = self.vals.len() - self.n0;
        if created > 0 {
            let v = *self.vals.last().unwrap();
            let e = self.best.entry(v).or_insert(u8::MAX);
            if (created as u8) < *e {
                *e = created as u8;
            }
        }
        if created == self.k {
            return;
        }
        let n = self.vals.len();
        for i in 0..n {
            for j in 0..n {
                for op in 0..4u8 {
                    if (op == 0 || op == 2) && j < i {
                        continue;
                    }
                    let uses_last = created > 0 && (i == n - 1 || j == n - 1);
                    if created > 0 && !uses_last && (i, j, op) <= prev {
                        continue;
                    }
                    let (a, b) = (self.vals[i], self.vals[j]);
                    let v = match op {
                        0 => a + b,
                        1 => {
                            if a > b {
                                a - b
                            } else {
                                continue;
                            }
                        }
                        2 => match a.checked_mul(b) {
                            Some(p) if a > 1 && b > 1 => p,
                            _ => continue,
                        },
                        _ => {
                            if b > 1 && a % b == 0 {
                                a / b
                            } else {
                                continue;
                            }
                        }
                    };
                    if v == 0 || v > self.lim || self.vals.contains(&v) {
                        continue;
                    }
                    self.vals.push(v);
                    self.go((i, j, op));
                    self.vals.pop();
                }
            }
        }
    }
}

fn parse(s: &str) -> Vec<u64> {
    s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
}

fn main() {
    let mut inp = String::new();
    io::stdin().read_to_string(&mut inp).unwrap();
    let l: Vec<&str> = inp.lines().collect();
    let lim: u64 = l[0].trim().parse().unwrap();
    let s = parse(l[1]);
    let ts = parse(l[2]);
    let mut k = 4;
    if l.len() > 3 {
        for kv in l[3].split_whitespace() {
            let (a, b) = kv.split_once('=').unwrap();
            if a == "k" {
                k = b.parse().unwrap();
            }
        }
    }
    let mut en = En { lim, vals: s.clone(), best: HashMap::new(), k, n0: s.len(), nodes: 0 };
    for &v in &s {
        en.best.insert(v, 0);
    }
    en.go((0, 0, 0));
    let best = en.best;
    let mut f: Vec<(u64, u8)> = best.iter().map(|(&a, &b)| (a, b)).collect();
    f.sort_unstable();
    let mut hc = [0usize; 8];
    for &(_, c) in &f {
        hc[c as usize] += 1;
    }
    eprintln!("nodes={} |F|={} by cost {:?}", en.nodes, f.len(), hc);
    let get = |x: u64| best.get(&x).copied();
    let mut hist = vec![0usize; 20];
    for &t in &ts {
        let mut b = 99u32;
        if let Some(c) = get(t) {
            b = c as u32;
        }
        for &(u, cu) in &f {
            let cu = cu as u32;
            if cu + 1 >= b {
                continue;
            }
            // t = u op v
            let mut cands = [0u64; 4];
            let mut nc = 0;
            if t > u {
                cands[nc] = t - u;
                nc += 1;
            }
            if t + u <= lim {
                cands[nc] = t + u;
                nc += 1;
            }
            if u > t {
                cands[nc] = u - t;
                nc += 1;
            }
            if u > 1 && t % u == 0 {
                cands[nc] = t / u;
                nc += 1;
            }
            for &v in &cands[..nc] {
                if let Some(cv) = get(v) {
                    b = b.min(cu + cv as u32 + 1);
                }
            }
            // t = u*q +- r
            if u >= 2 && u <= t / 2 && cu + 3 < b {
                let q = t / u;
                for (qq, r) in [(q, t - q * u), (q + 1, (q + 1) * u - t)] {
                    if r == 0 || qq < 2 {
                        continue;
                    }
                    if let (Some(cq), Some(cr)) = (get(qq), get(r)) {
                        b = b.min(cu + cq as u32 + cr as u32 + 2);
                    }
                }
            }
        }
        hist[b.min(19) as usize] += 1;
    }
    eprintln!("cost hist {:?}", &hist[..]);
    let tot: u32 = hist.iter().enumerate().map(|(c, &n)| c as u32 * n as u32).sum();
    eprintln!("sum (99 capped at 19) = {}", tot);
}
