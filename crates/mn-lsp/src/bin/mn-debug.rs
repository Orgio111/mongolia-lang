#![forbid(unsafe_code)]
use mn_core::{engine, frontend};
use std::io::{self, BufRead};
fn run() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("usage: mn-debug FILE")?;
    let src = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let image = frontend::parse(&src)
        .and_then(|p| engine::validate(&p)?.mir()?.compile(false))
        .map_err(|e| format!("{} {}", e.code, e.detail))?;
    let mut input = io::stdin().lock().lines();
    let mut stepping = true;
    let mut breakpoint = None;
    let (output, _) = image
        .execute_traced(Default::default(), |f, b, i, span| {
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
                        Some(Ok(cmd)) if cmd.starts_with("b ") => {
                            if let Ok(n) = cmd[2..].trim().parse::<usize>() {
                                breakpoint = Some(n);
                                stepping = false;
                                break;
                            }
                        }
                        Some(Ok(cmd)) if cmd != "c" => eprintln!("s | c | b LINE"),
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
