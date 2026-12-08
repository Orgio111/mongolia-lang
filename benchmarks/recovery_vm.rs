// Compile against the release mn-core library. The shell invocation is in PERFORMANCE_COMPARISON.md.
use mn_core::{
    engine::{
        machine::{Executable, Limits},
        validate,
    },
    frontend::parse,
};
use std::{hint::black_box, time::Instant};
fn time(mut f: impl FnMut()) -> u128 {
    let begin = Instant::now();
    for _ in 0..32 {
        f();
    }
    begin.elapsed().as_nanos() / 32
}
fn main() {
    let block = "(x*7+3)/2;".repeat(64);
    let row = vec!["1.0"; 8].join(",");
    let matrix = vec![format!("[{row}]"); 8].join(",");
    for (name, src) in [
        ("integer", format!("fn main(){{let x=13;{block}}}")),
        (
            "float",
            format!("fn main(){{let x=13.0;{}}}", "(x*7.0+3.0)/2.0;".repeat(64)),
        ),
        (
            "call",
            format!(
                "fn f(x:i64)->i64{{return x+1;}}fn main(){{{}}}",
                "f(7);".repeat(64)
            ),
        ),
        (
            "matmul8",
            format!("fn main(){{let x=[{matrix}];{}}}", "x@x;".repeat(16)),
        ),
    ] {
        let ast = parse(&src).unwrap();
        let c = validate(&ast).unwrap();
        let mir = c.mir().unwrap();
        let raw = mir.compile(false).unwrap();
        let opt = mir.compile(true).unwrap();
        let bytes = opt.encode().unwrap();
        assert_eq!(raw.run().unwrap(), c.run().unwrap());
        assert_eq!(opt.run().unwrap(), c.run().unwrap());
        let counts = [
            raw.execute(Limits::default()).unwrap().1.instructions,
            opt.execute(Limits::default()).unwrap().1.instructions,
        ];
        for batch in 0..25 {
            let mut ns = [0; 6];
            for j in 0..6 {
                let slot = (batch + j) % 6;
                ns[slot] = time(|| match slot {
                    0 => {
                        black_box(c.run().unwrap());
                    }
                    1 => {
                        black_box(raw.run().unwrap());
                    }
                    2 => {
                        black_box(opt.run().unwrap());
                    }
                    3 => {
                        black_box(c.mir().unwrap());
                    }
                    4 => {
                        black_box(mir.compile(true).unwrap().encode().unwrap());
                    }
                    _ => {
                        black_box(Executable::decode(&bytes).unwrap());
                    }
                });
            }
            if batch >= 5 {
                println!(
                    "{name},{batch},{},{},{},{},{},{},{},{},{}",
                    bytes.len(),
                    counts[0],
                    counts[1],
                    ns[0],
                    ns[1],
                    ns[2],
                    ns[3],
                    ns[4],
                    ns[5]
                );
            }
        }
    }
}
