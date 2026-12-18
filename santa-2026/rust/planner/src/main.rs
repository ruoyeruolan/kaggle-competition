//! planner: reads one puzzle from stdin (limit / start values / targets / optional key=value
//! options, one line each) and prints the program as `op i j d` lines.

use planner::engine::{dce, validate, EngParams, Engine, Instr, Puzzle};
use planner::search::Params;
use std::io::Read;

fn parse_line(line: Option<&str>, what: &str) -> Vec<u64> {
    line.unwrap_or_else(|| panic!("missing {what} line"))
        .split_whitespace()
        .map(|x| x.parse::<u64>().unwrap_or_else(|e| panic!("bad {what} value {x:?}: {e}")))
        .collect()
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).expect("cannot read stdin");
    let mut lines = inp.lines();
    let limit = parse_line(lines.next(), "limit");
    assert!(limit.len() == 1 && limit[0] >= 1, "limit line must hold one positive integer");
    let pz = Puzzle { limit: limit[0], start: parse_line(lines.next(), "start"), targets: parse_line(lines.next(), "targets") };
    assert!(!pz.start.is_empty() && pz.start.len() <= planner::NREG, "bad number of start values");
    assert!(pz.start.iter().chain(&pz.targets).all(|&v| v >= 1 && v <= pz.limit), "values must be in 1..=limit");

    let mut sp = Params::default();
    let mut ep = EngParams::default();
    // Restart budget in seconds (0 = one run), noise of the extra runs and their maximum number.
    let mut restart_s = 0.0f64;
    let mut restart_noise = 0.6f64;
    let mut restart_max = 64u64;
    for kv in lines.next().unwrap_or("").split_whitespace() {
        let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("option {kv:?} is not key=value"));
        let f = || v.parse::<f64>().unwrap_or_else(|e| panic!("bad option value {kv:?}: {e}"));
        match k {
            "cap" => sp.cap = f() as usize,
            "max_level" => sp.max_level = f() as usize,
            "partial_ratio" => sp.partial_ratio = f(),
            "cbits" => sp.cbits = f() as u32,
            "cmargin" => sp.cmargin = f() as u32,
            "pair_cap" => sp.pair_cap = f() as usize,
            "pair_cap_sub" => sp.pair_cap_sub = f() as usize,
            "topk" => sp.topk = f() as usize,
            "topk_sub" => sp.topk_sub = f() as usize,
            "depth" => sp.depth = f() as u32,
            "q1_cap" => sp.q1_cap = f() as usize,
            "dd_cap" => sp.dd_cap = f() as usize,
            "est_b" => sp.est_b = f(),
            "wmul" => sp.wmul = f() as u32,
            "trunc_mode" => sp.trunc_mode = f() as u32,
            "verbose" => sp.verbose = f() as u32,
            "restart_s" => restart_s = f(),
            "restart_noise" => restart_noise = f(),
            "restart_max" => restart_max = (f() as u64).max(1),
            "tie" => ep.tie = f() as u32,
            "bucket" => ep.bucket = (f() as u32).max(1),
            "time_s" => ep.time_s = f(),
            "noise" => ep.noise = f(),
            "seed" => ep.seed = f() as u64,
            "rel" => ep.rel = f() as u32,
            "seed_frac" => ep.seed_frac = f(),
            "seed_max" => ep.seed_max = f() as usize,
            "seed_bits" => ep.seed_bits = f() as u32,
            "seed_big" => ep.seed_big = f() as u64,
            "seed_cover" => ep.seed_cover = f() as u32,
            "ext_pen" => ep.ext_pen = f() as u32,
            "wide" => ep.wide = (f() as usize).max(1),
            "width" => ep.width = (f() as u32).clamp(2, planner::NREG as u32),
            _ => panic!("unknown option {k:?}"),
        }
    }

    // Run 1 is deterministic. While the restart budget lasts, further runs add noise to the
    // target choice; the shortest valid program is kept.
    let t0 = std::time::Instant::now();
    let lower_bound = pz.targets.iter().filter(|t| !pz.start.contains(t)).collect::<std::collections::HashSet<_>>().len();
    let mut best: Option<Vec<Instr>> = None;
    let mut runs = 0u64;
    loop {
        let mut ep_run = ep.clone();
        if runs > 0 {
            ep_run.seed = ep.seed + runs;
            ep_run.noise = restart_noise;
        }
        let mut eng = Engine::new(&pz, &sp, &ep_run);
        eng.run(&pz.start);
        let prog: Vec<Instr> = dce(&pz, &eng.program());
        match validate(&pz, &prog) {
            Ok(()) => {
                if best.as_ref().map_or(true, |b| prog.len() < b.len()) {
                    best = Some(prog);
                }
            }
            Err(e) => eprintln!("planner run {runs} produced an invalid program: {e}"),
        }
        runs += 1;
        let elapsed = t0.elapsed().as_secs_f64();
        let done = best.as_ref().map_or(false, |b| b.len() <= lower_bound);
        if done || runs >= restart_max || elapsed + elapsed / runs as f64 > restart_s {
            break;
        }
    }
    let Some(prog) = best else {
        eprintln!("planner produced no valid program");
        std::process::exit(2);
    };
    if sp.verbose >= 1 {
        eprintln!("runs {runs} best {} {:.2}s", prog.len(), t0.elapsed().as_secs_f64());
    }
    const OPS: [char; 4] = ['+', '-', '*', '/'];
    let mut out = String::new();
    for (op, i, j, d) in prog {
        out.push_str(&format!("{} {} {} {}\n", OPS[op as usize], i, j, d));
    }
    print!("{out}");
}
