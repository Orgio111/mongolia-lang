use omni_rust_core::oslot::{read_oslot, write_oslot, SlotMeta};
use omni_rust_core::syncslot::{
    check_utf8_integrity, decode_slots, encode_fixed_patch, encode_syncslot,
    encode_syncslot_scalar, SLOT_SIZE, VOCAB_SIZE,
};
use omni_rust_core::ternary::{pack_2bit, ternary_matmul_f32, ternary_matmul_scalar};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn build_bench_corpus(target_bytes: usize) -> Vec<u8> {
    let seed = "Сайн байна уу, OMNI-PEB! Монгол кирилл болон Англи код хосолсон тест.\n\
        функц бодох(жин: Тензор<бодит64, [2, 2]>) -> бодит64 { буцаах 1.0; }\n\
        fn settle_energy(e: f64, sigma: f64) -> f64 { 0.5 * (e * e) / (sigma * sigma) }\n\
        🚀🧠✨ Raw bytes and UTF-8 coexist safely in SyncSlot M=12!\n"
        .as_bytes();
    let mut buf = Vec::with_capacity(target_bytes + seed.len());
    while buf.len() < target_bytes {
        buf.extend_from_slice(seed);
    }
    buf.truncate(target_bytes);
    buf
}

fn cmd_info() {
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    println!("omni_rust_core v{}", env!("CARGO_PKG_VERSION"));
    println!("slot_size={SLOT_SIZE} vocab_size={VOCAB_SIZE} avx2={avx2}");
}

fn cmd_bench_syncslot() {
    let data = build_bench_corpus(4 * 1024 * 1024); // 4 MiB
    let iters = 5;

    let t0 = Instant::now();
    let mut slots_avx = Vec::new();
    for _ in 0..iters {
        slots_avx = encode_syncslot(&data);
    }
    let dt_avx = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut slots_scalar = Vec::new();
    for _ in 0..iters {
        slots_scalar = encode_syncslot_scalar(&data);
    }
    let dt_scalar = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let mut slots_fixed = Vec::new();
    for _ in 0..iters {
        slots_fixed = encode_fixed_patch(&data);
    }
    let dt_fixed = t2.elapsed().as_secs_f64();

    assert_eq!(slots_avx, slots_scalar, "AVX2 and scalar mismatch");
    assert_eq!(decode_slots(&slots_avx), data, "Round-trip mismatch");
    assert!(check_utf8_integrity(&slots_avx), "UTF-8 split detected");

    let mb_total = (data.len() * iters) as f64 / (1024.0 * 1024.0);
    println!("corpus_bytes={} iters={iters}", data.len());
    println!(
        "syncslot_avx2_mb_s={:.2} slots={} avg_bytes_per_slot={:.2}",
        mb_total / dt_avx,
        slots_avx.len(),
        data.len() as f64 / slots_avx.len() as f64
    );
    println!("syncslot_scalar_mb_s={:.2}", mb_total / dt_scalar);
    println!(
        "fixed_patch_mb_s={:.2} slots={}",
        mb_total / dt_fixed,
        slots_fixed.len()
    );
    println!("utf8_integrity=PASS roundtrip=PASS parity=PASS");
}

fn cmd_bench_ternary() {
    let (m, k, n) = (16usize, 512usize, 512usize);
    let gamma = 0.25f32;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let mut w_packed = Vec::with_capacity(n * k.div_ceil(4));
    let mut w_fp32 = Vec::with_capacity(n * k);
    for c in 0..n {
        let row: Vec<i8> = (0..k)
            .map(|j| (((c * 17 + j * 11) % 3) as i8) - 1)
            .collect();
        for &t in &row {
            w_fp32.push(t as f32 * gamma);
        }
        w_packed.extend(pack_2bit(&row));
    }

    let mut out_avx = vec![0.0f32; m * n];
    let mut out_scalar = vec![0.0f32; m * n];
    let mut out_fp32 = vec![0.0f32; m * n];

    let t0 = Instant::now();
    for _ in 0..10 {
        ternary_matmul_f32(&x, &w_packed, gamma, m, k, n, &mut out_avx).unwrap();
    }
    let dt_avx = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..10 {
        ternary_matmul_scalar(&x, &w_packed, gamma, m, k, n, &mut out_scalar).unwrap();
    }
    let dt_scalar = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    for _ in 0..10 {
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                let xr = &x[r * k..(r + 1) * k];
                let wr = &w_fp32[c * k..(c + 1) * k];
                for j in 0..k {
                    acc += xr[j] * wr[j];
                }
                out_fp32[r * n + c] = acc;
            }
        }
    }
    let dt_fp32 = t2.elapsed().as_secs_f64();

    let max_err = out_avx
        .iter()
        .zip(&out_fp32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let fp32_kb = (w_fp32.len() * 4) as f64 / 1024.0;
    let packed_kb = w_packed.len() as f64 / 1024.0;
    println!(
        "ternary_matmul m={m} k={k} n={n} max_err={max_err:.2e} avx2_ms={:.2} scalar_ms={:.2} fp32_ms={:.2}",
        dt_avx * 100.0,
        dt_scalar * 100.0,
        dt_fp32 * 100.0
    );
    println!(
        "weight_fp32_kb={fp32_kb:.1} weight_2bit_kb={packed_kb:.1} compression={:.2}x",
        fp32_kb / packed_kb
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: omni_rust_core <info|encode|decode|bench-syncslot|bench-ternary>");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "bench-syncslot" => cmd_bench_syncslot(),
        "bench-ternary" => cmd_bench_ternary(),
        "encode" => {
            if args.len() != 4 {
                eprintln!("Usage: omni_rust_core encode <input> <output.oslot>");
                std::process::exit(2);
            }
            let data = match fs::read(&args[2]) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Error: failed to read input file '{}': {e}", args[2]);
                    std::process::exit(1);
                }
            };
            let slots = encode_syncslot(&data);
            let meta: Vec<SlotMeta> = (0..slots.len())
                .map(|i| SlotMeta {
                    modality_id: 0,
                    flags: 0,
                    spatial_x: (i % 32767) as i16,
                    spatial_y: 0,
                    delta_t_ms: 0,
                })
                .collect();
            if let Err(e) = write_oslot(Path::new(&args[3]), &slots, &meta) {
                eprintln!("Error: failed to write .oslot '{}': {e}", args[3]);
                std::process::exit(1);
            }
            println!(
                "encoded {} bytes -> {} slots ({})",
                data.len(),
                slots.len(),
                args[3]
            );
        }
        "decode" => {
            if args.len() != 4 {
                eprintln!("Usage: omni_rust_core decode <input.oslot> <output>");
                std::process::exit(2);
            }
            let (slots, _) = match read_oslot(Path::new(&args[2])) {
                Ok(res) => res,
                Err(e) => {
                    eprintln!("Error: failed to read .oslot '{}': {e}", args[2]);
                    std::process::exit(1);
                }
            };
            let data = decode_slots(&slots);
            if let Err(e) = fs::write(&args[3], &data) {
                eprintln!("Error: failed to write output file '{}': {e}", args[3]);
                std::process::exit(1);
            }
            println!(
                "decoded {} slots -> {} bytes ({})",
                slots.len(),
                data.len(),
                args[3]
            );
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
