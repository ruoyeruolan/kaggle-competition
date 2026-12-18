//! Santa 2026 "Elf Calculator" solver core (key: archaeology).
//!
//! Input on stdin (plain text):
//!   line 1: value_limit
//!   line 2: starting values, space separated
//!   line 3: targets, space separated
//!   line 4 (optional): key=value options
//! Output on stdout: one instruction per line: "op i j d".
//!
//! Algorithm: greedy over targets. For the current register pool P we build a
//! cheap set C = P (cost 0) U L1 (one op over P) U L2 (one op over L1 x P).
//! A target is then searched exactly by meet-in-the-middle (cost <= 5) and,
//! failing that, by approximate splits t = c +- R, t = c*q +- R,
//! t = c1 + c2 +- R with recursion on the residual R.

use std::io::{self, Read, Write};

mod engine;
mod search;
use engine::*;

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).expect("read stdin");
    let mut lines = input.lines();
    let lim: u64 = lines.next().expect("limit line").trim().parse().expect("limit");
    let parse = |s: Option<&str>| -> Vec<u64> {
        s.unwrap_or("")
            .split_whitespace()
            .map(|x| x.parse::<u64>().expect("int"))
            .collect()
    };
    let start = parse(lines.next());
    let targets = parse(lines.next());
    let mut opts = Opts::default();
    if let Some(l) = lines.next() {
        for kv in l.split_whitespace() {
            let mut it = kv.splitn(2, '=');
            let k = it.next().unwrap_or("");
            let v = it.next().unwrap_or("");
            opts.set(k, v);
        }
    }
    if std::env::var_os("ARCH_RELPROBE").is_some() {
        // For each target: exact cost (<= 5) from start values plus all other targets.
        let mut out = Vec::new();
        for &t in &targets {
            let mut pool: Vec<u64> = start.clone();
            pool.extend(targets.iter().copied().filter(|&u| u != t));
            pool.sort_unstable();
            pool.dedup();
            let ch = Cheap::build(&pool, lim, true);
            out.push(exact(&ch, t, true).map_or(99, |f| f.cost));
        }
        println!("{}", out.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" "));
        return;
    }
    let prog = solve_puzzle(&start, &targets, lim, &opts);
    let out = io::stdout();
    let mut w = io::BufWriter::new(out.lock());
    for (op, i, j, d) in prog {
        writeln!(w, "{} {} {} {}", OPS[op as usize], i, j, d).unwrap();
    }
}
