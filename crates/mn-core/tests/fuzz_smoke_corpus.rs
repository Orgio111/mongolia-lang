//! Deterministic stable-Rust fuzz smoke harness (G02) covering seeds + 500 PRNG mutations
//! across all 10 mn-core fuzz domains without requiring nightly libFuzzer.

use mn_core::{
    auth::{verify_and_decode_mnbc, verify_and_read_mnmf},
    engine::{
        self,
        kernel::{
            build_tile_plan, execute_tile_kernel_f32, execute_tile_kernel_f64, lower_kernels,
            validate_dispatch, validate_tile_kernel_ir, WgslDeviceLimits,
        },
        machine::{Executable, Limits},
        validate,
        verifiers::{verify_cfg_dominance, verify_tensor_type},
        verify_all_passes,
    },
    frontend::{self, lex_bytes, Type},
    model_format::read_model_bounded,
    shape,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn mutate(&mut self, seed: &[u8]) -> Vec<u8> {
        let mut out = seed.to_vec();
        if out.is_empty() {
            out.push((self.next() & 0xff) as u8);
        }
        let ops = (self.next() % 4) + 1;
        for _ in 0..ops {
            let idx = (self.next() as usize) % out.len();
            match self.next() % 4 {
                0 => out[idx] ^= (self.next() & 0xff) as u8,
                1 => out[idx] = (self.next() & 0xff) as u8,
                2 if out.len() < 512 => out.insert(idx, (self.next() & 0xff) as u8),
                3 if out.len() > 1 => {
                    out.remove(idx);
                }
                _ => {}
            }
        }
        out
    }
}

#[test]
fn deterministic_fuzz_smoke_500_mutations_per_domain() {
    let mut rng = XorShift64(0x5eed_cafe_babe_0034);
    let src_seed =
        b"fn f(x: i64) -> i64 { if x > 0 { return x + 1; } return 0; } fn main() { print(f(2)); }";
    let kernel_seed =
        b"@tile(4, 4)\nkernel k(x: f32, y: f32) -> f32 { return x * 2.0 + y; }\nfn main() {}\n";
    let shape_seed = [2u8, 2, 2, 3, 3, 4];
    let key = b"smoke-verification-key-32-bytes!";
    let limits = WgslDeviceLimits::default();

    for i in 0..500usize {
        let src_bytes = if i == 0 {
            src_seed.to_vec()
        } else {
            rng.mutate(src_seed)
        };
        let _ = lex_bytes(&src_bytes);
        if let Ok(s) = std::str::from_utf8(&src_bytes) {
            if let Ok(prog) = frontend::parse(s) {
                let _ = engine::check(&prog);
                if let Ok(chk) = validate(&prog) {
                    let _ = verify_all_passes(&chk);
                    if i < 20 {
                        let _ = chk.run();
                    }
                }
            }
        }

        // Bytecode + checkpoint decoder domains.
        let mut raw = vec![0u8; (rng.next() % 96) as usize];
        for b in &mut raw {
            *b = (rng.next() & 0xff) as u8;
        }
        if let Ok(exe) = Executable::decode(&raw) {
            let _ = exe.execute(Limits {
                instructions: 64,
                live_values: 128,
                tensor_bytes: 4096,
            });
        }
        let _ = read_model_bounded(&raw, &["transformer", "omni_peb"], 65_536);
        let _ = verify_and_decode_mnbc(&raw, key, None, 65_536, None);
        let _ = verify_and_read_mnmf(&raw, key, &["transformer", "omni_peb"], 65_536, None);

        // Shape check domain.
        let sb = if i == 0 {
            shape_seed.to_vec()
        } else {
            rng.mutate(&shape_seed)
        };
        let ra = (sb.first().copied().unwrap_or(1) as usize % 5).max(1);
        let rb = (sb.get(1).copied().unwrap_or(1) as usize % 5).max(1);
        let a: Vec<usize> = (0..ra)
            .map(|j| sb.get(2 + j).copied().unwrap_or(1) as usize)
            .collect();
        let b: Vec<usize> = (0..rb)
            .map(|j| sb.get(2 + ra + j).copied().unwrap_or(1) as usize)
            .collect();
        let _ = shape::ShapeIR::static_shape(a.clone());
        let _ = shape::broadcast_shapes(&a, &b);
        let _ = shape::matmul_shapes(&a, &b);
        let _ = verify_tensor_type(&Type::Tensor(a[0], b[0]), 65_536);

        // IR CFG/SSA verifier domain.
        let nb = (raw.first().copied().unwrap_or(1) as usize % 6) + 1;
        let _ = verify_cfg_dominance(
            nb,
            raw.get(1).copied().unwrap_or(0) as usize % 3,
            |blk| vec![raw.get(2 + blk).copied().unwrap_or(0) as usize % (nb + 1)],
            |blk| raw.get(10 + blk).copied().unwrap_or(1) % 2 == 1,
            |blk| vec![raw.get(18 + blk).copied().unwrap_or(0) as usize % 4],
            |blk| vec![raw.get(26 + blk).copied().unwrap_or(0) as usize % 4],
        );

        // Kernel lowering & WGSL validation domain.
        let kb = if i == 0 {
            kernel_seed.to_vec()
        } else {
            rng.mutate(kernel_seed)
        };
        let _ = validate_dispatch(
            kb.first().copied().unwrap_or(0) as usize,
            kb.get(1).copied().unwrap_or(0) as usize,
            (
                kb.get(2).copied().unwrap_or(0) as usize,
                kb.get(3).copied().unwrap_or(0) as usize,
            ),
            &limits,
        );
        if let Ok(ks) = std::str::from_utf8(&kb) {
            if let Ok(kprog) = frontend::parse(ks) {
                for ir in lower_kernels(&kprog) {
                    let _ = validate_tile_kernel_ir(&ir, &limits);
                }
                for f in &kprog {
                    if let Some(plan) = build_tile_plan(f) {
                        let z32 = [0.0f32; 4];
                        let z64 = [0.0f64; 4];
                        let _ = execute_tile_kernel_f32(&plan, &[&z32, &z32], 2, 2, 2);
                        let _ = execute_tile_kernel_f64(&plan, &[&z64, &z64], 2, 2, 2);
                    }
                }
            }
        }
    }
}
