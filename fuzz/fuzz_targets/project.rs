#![no_main]
use libfuzzer_sys::fuzz_target;
use mn_core::{engine, frontend::project::Sources};
fuzz_target!(|input: &str| {
    let (root, lib) = input.split_once('\0').unwrap_or((input, ""));
    let mut sources = Sources::default();
    let parsed = sources.parse(root.to_owned(), |id| {
        if id == "lib" {
            Ok(lib.to_owned())
        } else {
            Err("unknown module".into())
        }
    });
    let result = parsed.and_then(|ast| {
        let p = engine::validate(&ast)?;
        let ast_output = p.run();
        let mir = p.mir()?;
        // Rejection is an expected outcome for out-of-subset programs.
        let _emitted = mir.mlir(|_| ("fuzz.mn".into(), 1, 1));
        let wire = mir.compile(true)?.encode()?;
        let vm = engine::machine::Executable::decode(&wire)?.run();
        assert_eq!(ast_output, vm);
        Ok(())
    });
    if let Err(e) = result {
        if let Some((_, text, local)) = sources.locate(&e) {
            assert!(text.get(local.span.start..local.span.end).is_some());
        }
    }
});
