//! Probe: exact minimum straight-line op count to reach a target from a base set.
//! stdin: line1 limit, line2 base values, line3 targets, line4 max depth.
//! Prints "t depth" (depth = 99 if not found within max depth).
use std::io::Read;

fn apply(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    let v: u128 = match op {
        0 => a as u128 + b as u128,
        1 => { if a > b { (a - b) as u128 } else { return None } }
        2 => a as u128 * b as u128,
        _ => { if b != 0 && a % b == 0 { (a / b) as u128 } else { return None } }
    };
    if v == 0 || v > lim as u128 { None } else { Some(v as u64) }
}

/// true if t = x op y for some x,y in s
fn one_step(s: &[u64], t: u64, lim: u64) -> bool {
    for &a in s {
        for &b in s {
            for op in 0..4 {
                if apply(op, a, b, lim) == Some(t) { return true; }
            }
        }
    }
    false
}

fn dfs(s: &mut Vec<u64>, t: u64, rem: u32, lim: u64, nodes: &mut u64, cap: u64) -> bool {
    if rem == 1 { return one_step(s, t, lim); }
    *nodes += 1;
    if *nodes > cap { return false; }
    let n = s.len();
    for i in 0..n {
        for j in 0..n {
            for op in 0..4u8 {
                if (op == 0 || op == 2) && j < i { continue; }
                if let Some(v) = apply(op, s[i], s[j], lim) {
                    if s.contains(&v) { continue; }
                    s.push(v);
                    let ok = dfs(s, t, rem - 1, lim, nodes, cap);
                    s.pop();
                    if ok { return true; }
                }
            }
        }
    }
    false
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut l = inp.lines();
    let lim: u64 = l.next().unwrap().trim().parse().unwrap();
    let p = |s: &str| s.split_whitespace().map(|x| x.parse::<u64>().unwrap()).collect::<Vec<_>>();
    let base = p(l.next().unwrap());
    let ts = p(l.next().unwrap());
    let maxd: u32 = l.next().unwrap().trim().parse().unwrap();
    const NODE_CAP: u64 = 400_000_000;
    for &t in &ts {
        let mut found = 99;
        if base.contains(&t) { found = 0; } else {
            for d in 1..=maxd {
                let mut s = base.clone();
                let mut nodes = 0;
                if dfs(&mut s, t, d, lim, &mut nodes, NODE_CAP) { found = d; break; }
                if nodes > NODE_CAP { found = 98; break; }
            }
        }
        println!("{} {}", t, found);
    }
}
