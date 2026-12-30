# Conformance Parity Suite (`B04` / `VXN-074`, `VXN-097`, `VXN-105`)

Shared AST / Bytecode VM (no-opt & opt) / Native C parity tests live in [`crates/mn-core/tests/conformance_parity.rs`](../../crates/mn-core/tests/conformance_parity.rs).
Run with:

```bash
cargo test -p mn-core --test conformance_parity --locked
```
