#![forbid(unsafe_code)]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("mn-lsp [--stdio] [--help] [--version]");
        return Ok(());
    }
    if args.iter().any(|a| a == "--version") {
        println!("mn-lsp {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    mn_lsp::lsp::run_stdio()
}
