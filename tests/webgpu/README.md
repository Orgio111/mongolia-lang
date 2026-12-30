# WebGPU / WGSL Backend Safety Suite (`E03`)

WGSL emitter validation, zero-no-op checks, `WgslDeviceLimits`, dispatch overflow checks, and CPU numerical reference parity tests live in [`crates/mn-core/tests/webgpu_safety.rs`](../../crates/mn-core/tests/webgpu_safety.rs).
Run with:

```bash
cargo test -p mn-core --test webgpu_safety --locked
```
