//! `mn bench` — Timed benchmark runner across `interpreter`, `vm`, and `jit` backends.

use mn_cache::sha256_hex;
use mn_core::{engine, frontend};
use std::{fs, io::Write, path::PathBuf, time::Instant};

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let mut file: Option<PathBuf> = None;
    let mut runs: usize = 5;
    let mut warmup: usize = 1;
    let mut backend = "vm".to_string();
    let mut format = "text".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(
                    std::io::stdout(),
                    "mn bench FILE [--runs N] [--warmup N] [--backend interpreter|vm|jit] [--format=text|json|md]"
                );
                return Ok(());
            }
            "--runs" if i + 1 < args.len() => {
                runs = args[i + 1]
                    .parse()
                    .map_err(|_| (2, "invalid --runs".to_string()))?;
                i += 2;
            }
            "--warmup" if i + 1 < args.len() => {
                warmup = args[i + 1]
                    .parse()
                    .map_err(|_| (2, "invalid --warmup".to_string()))?;
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = args[i + 1].clone();
                i += 2;
            }
            "--format=json" => {
                format = "json".into();
                i += 1;
            }
            "--format=md" => {
                format = "md".into();
                i += 1;
            }
            "--format=text" => {
                format = "text".into();
                i += 1;
            }
            "--format" if i + 1 < args.len() => {
                format = args[i + 1].clone();
                i += 2;
            }
            a if !a.starts_with('-') => {
                file = Some(PathBuf::from(a));
                i += 1;
            }
            other => return Err((2, format!("unknown bench option {other}"))),
        }
    }
    let Some(path) = file else {
        return Err((2, "usage: mn bench FILE [--runs N] [--warmup N] [--backend interpreter|vm|jit] [--format=text|json|md]".into()));
    };
    if runs == 0 {
        return Err((2, "--runs must be >= 1".into()));
    }
    if !matches!(backend.as_str(), "interpreter" | "vm" | "jit") {
        return Err((2, "--backend must be interpreter, vm, or jit".into()));
    }
    let src = fs::read_to_string(&path).map_err(|e| (1, e.to_string()))?;
    let prog = frontend::parse(&src).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let checked = engine::validate(&prog).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let image = if backend == "interpreter" {
        None
    } else {
        Some(
            checked
                .mir()
                .and_then(|m| m.compile(true))
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?,
        )
    };
    let exec_once = || -> Result<String, (u8, String)> {
        match backend.as_str() {
            "interpreter" => checked
                .run()
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail))),
            "vm" => image
                .as_ref()
                .unwrap()
                .run()
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail))),
            _ => image
                .as_ref()
                .unwrap()
                .execute_jit(mn_core::engine::machine::Limits::default())
                .map(|(out, _, _)| out)
                .map_err(|t| (1, format!("{}: {}", t.error.code, t.error.detail))),
        }
    };
    let mut last_out = String::new();
    for _ in 0..warmup {
        last_out = exec_once()?;
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        last_out = exec_once()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let min_ms = samples[0];
    let max_ms = samples[samples.len() - 1];
    let median_ms = samples[samples.len() / 2];
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let out_hash = sha256_hex(last_out.as_bytes());

    match format.as_str() {
        "json" => {
            let _ = writeln!(
                std::io::stdout(),
                "{{\"file\":\"{}\",\"backend\":\"{backend}\",\"runs\":{runs},\"warmup\":{warmup},\"min_ms\":{min_ms:.4},\"median_ms\":{median_ms:.4},\"mean_ms\":{mean_ms:.4},\"max_ms\":{max_ms:.4},\"output_sha256\":\"{out_hash}\"}}",
                path.display().to_string().replace('"', "\\\"")
            );
        }
        "md" => {
            let _ = writeln!(
                std::io::stdout(),
                "| File | Backend | Runs | Min (ms) | Median (ms) | Mean (ms) | Max (ms) |\n|---|---|---:|---:|---:|---:|---:|\n| `{}` | `{backend}` | {runs} | {min_ms:.3} | {median_ms:.3} | {mean_ms:.3} | {max_ms:.3} |",
                path.display()
            );
        }
        _ => {
            let _ = writeln!(
                std::io::stdout(),
                "bench {} (backend={backend}, runs={runs}, warmup={warmup}): min={min_ms:.3}ms median={median_ms:.3}ms mean={mean_ms:.3}ms max={max_ms:.3}ms sha256={}",
                path.display(),
                &out_hash[..16]
            );
        }
    }
    Ok(())
}
