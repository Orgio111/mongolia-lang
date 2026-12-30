#![forbid(unsafe_code)]
use mn_core::{engine, frontend};
use std::io::{self, BufRead};

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--help") | Some("-h") => {
            println!("usage: mn-debug --dap | mn-debug FILE");
            return Ok(());
        }
        Some("--dap") => return mn_lsp::dap::run_stdio(),
        _ => {}
    }
    let path = args
        .first()
        .ok_or("usage: mn-debug --dap | mn-debug FILE")?;
    let src = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let image = frontend::parse(&src)
        .and_then(|p| engine::validate(&p)?.mir()?.compile(false))
        .map_err(|e| format!("{} {}", e.code, e.detail))?;
    let mut input = io::stdin().lock().lines();
    let mut stepping = true;
    let mut breakpoint: Option<usize> = None;
    let mut locals_snap: Vec<String> = Vec::new();
    let (output, _) = image
        .execute_traced_locals(Default::default(), |f, b, i, span, locals| {
            locals_snap = locals.to_vec();
            if !stepping && breakpoint.is_none() {
                return;
            }
            let line = src
                .get(..span.start)
                .unwrap_or("")
                .bytes()
                .filter(|&x| x == b'\n')
                .count()
                + 1;
            if stepping || breakpoint == Some(line) {
                breakpoint = None;
                eprintln!(
                    "fn#{f} block#{b} pc={i} line={line} bytes={}..{}",
                    span.start, span.end
                );
                loop {
                    match input.next() {
                        Some(Ok(cmd)) if cmd == "s" => {
                            stepping = true;
                            break;
                        }
                        Some(Ok(cmd)) if cmd == "v" => {
                            if locals_snap.is_empty() {
                                eprintln!("(no locals)");
                            } else {
                                for (idx, val) in locals_snap.iter().enumerate() {
                                    eprintln!("  ${idx} = {val}");
                                }
                            }
                            eprintln!("s | c | b LINE | v");
                        }
                        Some(Ok(cmd)) if cmd.starts_with("b ") => {
                            if let Ok(n) = cmd[2..].trim().parse::<usize>() {
                                breakpoint = Some(n);
                                stepping = false;
                                break;
                            }
                        }
                        Some(Ok(cmd)) if cmd == "q" => {
                            stepping = false;
                            break;
                        }
                        Some(Ok(cmd)) if cmd != "c" => eprintln!("s | c | b LINE | v"),
                        _ => {
                            stepping = false;
                            break;
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("{} {} frames={:?}", e.error.code, e.error.detail, e.frames))?;
    print!("{output}");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
