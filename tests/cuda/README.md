# CUDA / GPU Lifecycle Safety Suite (`E02`/`E04`, `VXN-076`)

Host-verified RAII slab pool, cross-device isolation, stream/event ordering, cancellation, OOM recovery, strict precision negotiation, and `ResidentTensorDyn` multi-op tests live in [`crates/mn-core/tests/gpu_lifecycle_safety.rs`](../../crates/mn-core/tests/gpu_lifecycle_safety.rs).
Run with:

```bash
cargo test -p mn-core --test gpu_lifecycle_safety --locked
```

Physical NVIDIA RTX 4050 live kernel dispatch is honestly classified as `NOT EXECUTED (NO HOST GPU)` on CPU-only sandbox hosts.
