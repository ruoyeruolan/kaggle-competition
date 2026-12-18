//! Probe 2: given a pool P (line 2) and targets (line 3), report the minimal cost (<=5) of each
//! target via F1 = P op P, F2 = F1 op (P u F1), and t = F_a op F_b (cost a + b + 1, no sharing).
use std::collections::HashMap;
use std::io::{self, Read};

fn ops(a: u64, b: u64, lim: u64, out: &mut Vec<u64>) {
    out.clear();
    let s = a + b;
    if s <= lim {
        out.push(s);
    }
    if a > b {
        out.push(a - b);
        if b > 1 && a % b == 0 {
            out.push(a / b);
        }
    } else if b > a {
        out.push(b - a);
        if a > 1 && b % a == 0 {
            out.push(b / a);
        }
    }
    if let Some(p) = a.checked_mul(b) {
        if p <= lim && a > 1 && b > 1 {
            out.push(p);
        }
    }
}

fn inv(t: u64, y: u64, lim: u64, out: &mut Vec<u64>) {
    out.clear();
    if t > y {
        out.push(t - y);
    }
    if t + y <= lim {
        out.push(t + y);
    }
    if y > t {
        out.push(y - t);
        if y % t == 0 {
            out.push(y / t);
        }
    }
    if y > 1 && t % y == 0 {
        out.push(t / y);
    }
    if y > 1 {
        if let Some(u) = t.checked_mul(y) {
            if u <= lim {
                out.push(u);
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
    let pool = parse(l[1]);
    let ts = parse(l[2]);
    let mut cost: HashMap<u64, u8> = HashMap::new();
    for &p in &pool {
        cost.insert(p, 0);
    }
    let mut buf = Vec::new();
    let mut f1 = Vec::new();
    for i in 0..pool.len() {
        for j in i..pool.len() {
            ops(pool[i], pool[j], lim, &mut buf);
            for &v in &buf {
                if !cost.contains_key(&v) {
                    cost.insert(v, 1);
                    f1.push(v);
                }
            }
        }
    }
    let mut f2 = Vec::new();
    let q: Vec<u64> = pool.iter().chain(f1.iter()).cloned().collect();
    for (k, &x) in f1.iter().enumerate() {
        for &y in q[..pool.len() + k + 1].iter() {
            ops(x, y, lim, &mut buf);
            for &v in &buf {
                if !cost.contains_key(&v) {
                    cost.insert(v, 2);
                    f2.push(v);
                }
            }
        }
    }
    eprintln!("pool={} f1={} f2={}", pool.len(), f1.len(), f2.len());
    let mut hist = [0usize; 7];
    let mut inb = Vec::new();
    for &t in &ts {
        let mut best = 6u8;
        if let Some(&c) = cost.get(&t) {
            best = c;
        }
        // t = u op y, y over pool, f1, f2: cost = c(y) + c(u) + 1
        let sides: [(&[u64], u8); 3] = [(&pool, 0), (&f1, 1), (&f2, 2)];
        for (ys, cy) in sides.iter() {
            if cy + 1 >= best {
                continue;
            }
            for &y in ys.iter() {
                inv(t, y, lim, &mut inb);
                for &u in &inb {
                    if let Some(&cu) = cost.get(&u) {
                        let c = cu + cy + 1;
                        if c < best {
                            best = c;
                        }
                    }
                }
            }
        }
        hist[best as usize] += 1;
        println!("{t} bits={} cost{}{}", 64 - t.leading_zeros(), if best == 6 { ">" } else { "=" }, best.min(5));
    }
    eprintln!("hist(0..5,>5) {:?}", hist);
}
