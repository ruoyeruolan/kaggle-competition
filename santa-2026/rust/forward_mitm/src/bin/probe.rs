//! Probe: exact minimal straight-line chain length for each target alone, from the start values.
//! Input like the main binary (limit / starts / targets / "maxd=N"). Output: per target, its
//! minimal length (or ">maxd") and the chain.
use std::io::{self, Read};

const MAX_VALS: usize = 32;

struct Dfs {
    limit: u64,
    t: u64,
    vals: [u64; MAX_VALS],
    used: [bool; MAX_VALS],
    n: usize,
    chain: Vec<(u8, u64, u64, u64)>,
    nodes: u64,
}

fn ap(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    let v = match op {
        0 => a.checked_add(b)?,
        1 => {
            if a > b {
                a - b
            } else {
                return None;
            }
        }
        2 => a.checked_mul(b)?,
        _ => {
            if b > 0 && a % b == 0 && b > 1 {
                a / b
            } else {
                return None;
            }
        }
    };
    if v == 0 || v > lim {
        None
    } else {
        Some(v)
    }
}

impl Dfs {
    fn has(&self, v: u64) -> bool {
        self.vals[..self.n].contains(&v)
    }
    fn last_ok(&mut self) -> Option<(u8, u64, u64)> {
        for i in 0..self.n {
            for j in 0..self.n {
                for op in 0..4u8 {
                    if op == 0 || op == 2 {
                        if j < i {
                            continue;
                        }
                    }
                    if ap(op, self.vals[i], self.vals[j], self.limit) == Some(self.t) {
                        return Some((op, self.vals[i], self.vals[j]));
                    }
                }
            }
        }
        None
    }
    /// rem = ops remaining including the final op producing t. n_start = number of start values.
    fn go(&mut self, rem: u32, n_start: usize, prev: (usize, usize, u8)) -> bool {
        self.nodes += 1;
        let unused = (n_start..self.n).filter(|&k| !self.used[k]).count() as u32;
        if unused > rem + 1 - 1 + 1 {
            return false;
        }
        if rem == 1 {
            if let Some((op, a, b)) = self.last_ok() {
                // all created values must be used (else chain not minimal anyway; accept)
                self.chain.push((op, a, b, self.t));
                return true;
            }
            return false;
        }
        if self.n >= MAX_VALS {
            return false;
        }
        let last = self.n - 1;
        for i in 0..self.n {
            for j in 0..self.n {
                for op in 0..4u8 {
                    if (op == 0 || op == 2) && j < i {
                        continue;
                    }
                    // canonical order: must use the previous new value or be lexicographically after prev
                    let uses_last = self.n > n_start && (i == last || j == last);
                    if self.n > n_start && !uses_last && (i, j, op) <= prev {
                        continue;
                    }
                    let v = match ap(op, self.vals[i], self.vals[j], self.limit) {
                        Some(v) => v,
                        None => continue,
                    };
                    if v == self.t {
                        self.chain.push((op, self.vals[i], self.vals[j], v));
                        return true;
                    }
                    if self.has(v) {
                        continue;
                    }
                    let (ui, uj) = (self.used[i], self.used[j]);
                    self.used[i] = true;
                    self.used[j] = true;
                    self.vals[self.n] = v;
                    self.used[self.n] = false;
                    self.n += 1;
                    self.chain.push((op, self.vals[i], self.vals[j], v));
                    if self.go(rem - 1, n_start, (i, j, op)) {
                        return true;
                    }
                    self.chain.pop();
                    self.n -= 1;
                    self.used[i] = ui;
                    self.used[j] = uj;
                }
            }
        }
        false
    }
}

fn parse(s: &str) -> Vec<u64> {
    s.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
}

fn main() {
    let mut inp = String::new();
    io::stdin().read_to_string(&mut inp).unwrap();
    let l: Vec<&str> = inp.lines().collect();
    let limit: u64 = l[0].trim().parse().unwrap();
    let s = parse(l[1]);
    let ts = parse(l[2]);
    let mut maxd = 5u32;
    let mut node_cap = 2_000_000_000u64;
    if l.len() > 3 {
        for kv in l[3].split_whitespace() {
            let (k, v) = kv.split_once('=').unwrap();
            match k {
                "maxd" => maxd = v.parse().unwrap(),
                "nodes" => node_cap = v.parse().unwrap(),
                _ => panic!("param {k}"),
            }
        }
    }
    let _ = node_cap;
    for &t in &ts {
        if s.contains(&t) {
            println!("{t} 0");
            continue;
        }
        let mut found = None;
        let mut total_nodes = 0;
        for d in 1..=maxd {
            let mut df = Dfs { limit, t, vals: [0; MAX_VALS], used: [false; MAX_VALS], n: s.len(), chain: vec![], nodes: 0 };
            df.vals[..s.len()].copy_from_slice(&s);
            for k in 0..s.len() {
                df.used[k] = true;
            }
            let ok = df.go(d, s.len(), (0, 0, 0));
            total_nodes += df.nodes;
            if ok {
                found = Some((d, df.chain.clone()));
                break;
            }
        }
        match found {
            Some((d, ch)) => {
                let txt: Vec<String> = ch.iter().map(|(op, a, b, v)| format!("{}{}{}={}", a, ["+", "-", "*", "/"][*op as usize], b, v)).collect();
                println!("{t} {d} nodes={total_nodes} {}", txt.join(" "));
            }
            None => println!("{t} >{maxd} nodes={total_nodes}"),
        }
    }
}
