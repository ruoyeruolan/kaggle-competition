//! basis_horner: Santa 2026 Elf Calculator solver core.
//!
//! Input (stdin), one puzzle per line:  id;limit;s1,s2,..;t1,t2,..
//! Output (stdout), one line per puzzle: id;cost;op i j d|op i j d|...
//! Args: [threads] [key=value ...] (see Params).
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

mod search;
use search::*;

fn parse_list(s: &str) -> Vec<u64> {
    s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<u64>().expect("bad int")).collect()
}

/// Replays a program; returns Err on any rule violation.
fn validate(prog: &[Ins], start: &[u64], targets: &[u64], lim: u64) -> Result<usize, String> {
    if prog.len() > 4096 {
        return Err("too long".into());
    }
    let mut reg = [0u64; NREG];
    for (i, &v) in start.iter().enumerate() {
        reg[i] = v;
    }
    let mut need: HashSet<u64> = targets.iter().copied().collect();
    for v in start {
        need.remove(v);
    }
    for (k, ins) in prog.iter().enumerate() {
        let (a, b) = (reg[ins.i as usize], reg[ins.j as usize]);
        if a == 0 || b == 0 {
            return Err(format!("step {k}: undefined"));
        }
        let v = apply(ins.op, a, b, lim).ok_or_else(|| format!("step {k}: invalid op"))?;
        reg[ins.d as usize] = v;
        need.remove(&v);
    }
    if !need.is_empty() {
        return Err(format!("{} targets missing", need.len()));
    }
    Ok(prog.len())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = 1usize;
    let mut params = Params::default();
    for a in &args {
        if let Some((k, v)) = a.split_once('=') {
            params.set(k, v);
        } else {
            threads = a.parse().expect("threads");
        }
    }
    let lines: Vec<String> = io::stdin().lock().lines().map(|l| l.expect("read")).filter(|l| !l.trim().is_empty()).collect();
    let results: Vec<Mutex<Option<String>>> = (0..lines.len()).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= lines.len() {
                    break;
                }
                let parts: Vec<&str> = lines[k].split(';').collect();
                let (id, lim, start, targets) = (parts[0], parts[1].parse::<u64>().expect("lim"), parse_list(parts[2]), parse_list(parts[3]));
                let prog = solve(&start, &targets, lim, &params);
                let prog = if params.dce > 0 { dce(&prog, &start, &targets, lim) } else { prog };
                let cost = validate(&prog, &start, &targets, lim).unwrap_or_else(|e| panic!("{id}: invalid program: {e}"));
                let body: Vec<String> = prog.iter().map(|x| format!("{} {} {} {}", OPCH[x.op as usize], x.i, x.j, x.d)).collect();
                *results[k].lock().unwrap() = Some(format!("{id};{cost};{}", body.join("|")));
            });
        }
    });
    let out = io::stdout();
    let mut o = out.lock();
    for r in results {
        writeln!(o, "{}", r.into_inner().unwrap().unwrap()).unwrap();
    }
}
