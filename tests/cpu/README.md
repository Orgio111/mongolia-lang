# CPU SIMD Safety & Parity Suite (`E01`)

Regression tests live in [`crates/mn-core/tests/cpu_simd_safety.rs`](../../crates/mn-core/tests/cpu_simd_safety.rs).
Run with:

```bash
cargo test -p mn-core --test cpu_simd_safety --locked
```

Covers runtime feature detection (`AVX2`/`FMA`/`AVX-VNNI` with scalar fallback), odd/unaligned tail lengths (`0, 1, 3, 7, 15, 17, 33, 65`), length-mismatch/overflow errors, and 4-thread dispatch safety across FP32/FP64/INT8/BF16/FP16/BitNet ternary/NF4 kernels.
