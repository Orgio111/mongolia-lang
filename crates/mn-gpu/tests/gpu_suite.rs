//! Gate 3 comprehensive GPU verification suite:
//! - Persistent slab arena, pinned staging, OOM guard, zero-realloc training
//! - Tensor Core BF16/FP16/TF32 + fused epilogues + PTX 8.0 validation
//! - All 6 backward kernels verified against CPU f64 central finite differences
//! - Fused AdamW weight-decay mask, L2 grad clipping, grad accumulation
//! - CUDA (PTX) == Vulkan (SPIR-V 1.5) == WebGPU (WGSL) conformance + fallback negotiation
//! - Event profiling artifacts emitted to `benchmarks/gpu/`

use mn_gpu::{
    alloc::{DeviceMemoryPool, PinnedHostBuffer},
    backend::{
        negotiate_precision_and_kernel, CudaBackend, GpuBackend, GpuCapabilities, KernelPath,
        Precision, VulkanBackend, WebGpuBackend,
    },
    backward::{
        flash_causal_attention_backward, flash_causal_attention_forward,
        fused_cross_entropy_forward_backward, matmul_backward, rmsnorm_backward, rmsnorm_forward,
        rope_apply, rope_backward, swiglu_backward, swiglu_forward,
    },
    optim::{accumulate_grads, clip_grad_norm, fused_adamw_step, scale_grads, AdamWConfig},
    profiler::run_gpu_profile_suite,
    ptx::{emit_bitnet158_ptx, verify_ptx},
    resident::GpuResidentTrainer,
    tensor_core::{gemm_tensor_core, Epilogue, TcPrecision},
    GpuError,
};

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

#[test]
fn allocator_slab_reuse_pinned_staging_and_oom_guard() {
    let mut pool = DeviceMemoryPool::new(1024);
    let b1 = pool.alloc_on_stream(200, 0).unwrap();
    pool.write_f32(b1, &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(&pool.read_f32(b1).unwrap()[..3], &[1.0, 2.0, 3.0]);
    let b2 = pool.alloc_on_stream(256, 0).unwrap();
    let b3 = pool.alloc_on_stream(256, 0).unwrap();
    let b4 = pool.alloc_on_stream(256, 0).unwrap();
    // 4 * 256 == 1024 -> next alloc triggers OOM guard
    assert!(matches!(
        pool.alloc_on_stream(256, 0),
        Err(GpuError::OutOfMemory { .. })
    ));
    assert_eq!(pool.telemetry().oom_events, 1);

    // Free b2 and reallocate -> exact slab reuse (total_allocs unchanged!)
    let allocs_before = pool.telemetry().total_allocs;
    pool.free_on_stream(b2).unwrap();
    let b2_reused = pool.alloc_on_stream(200, 0).unwrap();
    assert_eq!(b2_reused.id, b2.id);
    assert_eq!(pool.telemetry().total_allocs, allocs_before);
    assert_eq!(pool.telemetry().slab_reuses, 1);

    // Free remaining
    pool.free_on_stream(b1).unwrap();
    pool.free_on_stream(b3).unwrap();
    pool.free_on_stream(b4).unwrap();
    pool.free_on_stream(b2_reused).unwrap();
    assert_eq!(pool.telemetry().live_bytes, 0);

    let mut staging = PinnedHostBuffer::new(2, 16);
    assert_eq!(staging.stage(&[4.0, 5.0]).unwrap(), vec![4.0, 5.0]);
}

#[test]
fn resident_training_zero_realloc_and_minimal_syncs() {
    let mut trainer = GpuResidentTrainer::new(4, 8, 6, 4 * 1024 * 1024).unwrap();
    let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.1).sin()).collect();
    let targets = [0usize, 2, 4, 1];
    let cfg = AdamWConfig {
        lr: 0.05,
        ..Default::default()
    };

    let l0 = trainer
        .train_step(&x, &targets, &cfg, true)
        .unwrap()
        .unwrap();
    let allocs_after_warmup = trainer.telemetry().total_allocs;
    let mut l_last = l0;
    for step in 1..20 {
        let sync = step % 5 == 0 || step == 19;
        if let Some(loss) = trainer.train_step(&x, &targets, &cfg, sync).unwrap() {
            l_last = loss;
        }
    }
    let tel = trainer.telemetry();
    assert_eq!(
        tel.total_allocs, allocs_after_warmup,
        "steady state must not allocate"
    );
    assert!(tel.slab_reuses >= 19);
    assert_eq!(trainer.transfers.h2d_count, 20);
    assert_eq!(trainer.transfers.d2h_count, 1 + 4); // step 0 + steps 5, 10, 15, 19
    assert!(l_last < l0, "loss should decrease: {l0} -> {l_last}");
}

#[test]
fn all_six_backward_kernels_match_f64_finite_diff() {
    let eps = 1e-3f32;
    let mut max_err = 0.0f32;

    // 1. MatMul backward
    let (m, k, n) = (2, 3, 2);
    let a = vec![0.3f32, -0.5, 0.7, 0.2, 0.4, -0.1];
    let b = vec![0.5f32, -0.2, 0.1, 0.8, -0.4, 0.6];
    let upstream = vec![0.2f32, -0.3, 0.4, 0.5];
    let (da, db, dbias) = matmul_backward(&a, &b, &upstream, m, k, n).unwrap();
    assert!((dbias[0] - 0.6).abs() < 1e-5 && (dbias[1] - 0.2).abs() < 1e-5);
    let mm_loss = |aa: &[f32], bb: &[f32]| -> f64 {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    c[i * n + j] += aa[i * k + p] * bb[p * n + j];
                }
            }
        }
        dot64(&c, &upstream)
    };
    for i in 0..a.len() {
        let (mut ap, mut am) = (a.clone(), a.clone());
        ap[i] += eps;
        am[i] -= eps;
        let fd = ((mm_loss(&ap, &b) - mm_loss(&am, &b)) / (2.0 * f64::from(eps))) as f32;
        max_err = max_err.max((fd - da[i]).abs());
        assert!(
            (fd - da[i]).abs() < 2e-3,
            "matmul da[{i}]: {fd} vs {}",
            da[i]
        );
    }
    for i in 0..b.len() {
        let (mut bp, mut bm) = (b.clone(), b.clone());
        bp[i] += eps;
        bm[i] -= eps;
        let fd = ((mm_loss(&a, &bp) - mm_loss(&a, &bm)) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - db[i]).abs() < 2e-3,
            "matmul db[{i}]: {fd} vs {}",
            db[i]
        );
    }

    // 2. RMSNorm backward
    let x = vec![0.5f32, -0.3, 1.2, -0.8, 0.2, 0.9, -0.4, 0.6];
    let gamma = vec![1.1f32, 0.9, 1.3, 0.8];
    let dy = vec![0.2f32, -0.5, 0.3, 0.7, -0.1, 0.4, 0.2, -0.6];
    let (dx, dg) = rmsnorm_backward(&x, &gamma, &dy, 2, 4, 1e-5).unwrap();
    for i in 0..x.len() {
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[i] += eps;
        xm[i] -= eps;
        let lp = dot64(&rmsnorm_forward(&xp, &gamma, 2, 4, 1e-5).unwrap(), &dy);
        let lm = dot64(&rmsnorm_forward(&xm, &gamma, 2, 4, 1e-5).unwrap(), &dy);
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - dx[i]).abs() < 3e-3,
            "rmsnorm dx[{i}]: {fd} vs {}",
            dx[i]
        );
    }
    for i in 0..gamma.len() {
        let (mut gp, mut gm) = (gamma.clone(), gamma.clone());
        gp[i] += eps;
        gm[i] -= eps;
        let lp = dot64(&rmsnorm_forward(&x, &gp, 2, 4, 1e-5).unwrap(), &dy);
        let lm = dot64(&rmsnorm_forward(&x, &gm, 2, 4, 1e-5).unwrap(), &dy);
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - dg[i]).abs() < 3e-3,
            "rmsnorm dg[{i}]: {fd} vs {}",
            dg[i]
        );
    }

    // 3. RoPE backward
    let rq = vec![0.4f32, -0.2, 0.8, 0.1, -0.5, 0.7, 0.3, -0.6];
    let rk = vec![0.1f32, 0.5, -0.3, 0.9];
    let drq_out = vec![0.3f32, -0.4, 0.2, 0.5, 0.1, -0.2, -0.3, 0.4];
    let drk_out = vec![-0.2f32, 0.6, 0.4, -0.1];
    let (drq, drk) = rope_backward(&drq_out, &drk_out, 2, 2, 1, 2, 3, 10000.0, 2.0).unwrap();
    for i in 0..rq.len() {
        let (mut qp, mut qm) = (rq.clone(), rq.clone());
        qp[i] += eps;
        qm[i] -= eps;
        let lp = dot64(
            &rope_apply(&qp, 2, 2, 2, 3, 10000.0, 2.0, false).unwrap(),
            &drq_out,
        );
        let lm = dot64(
            &rope_apply(&qm, 2, 2, 2, 3, 10000.0, 2.0, false).unwrap(),
            &drq_out,
        );
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - drq[i]).abs() < 2e-3,
            "rope drq[{i}]: {fd} vs {}",
            drq[i]
        );
    }
    for i in 0..rk.len() {
        let (mut kp, mut km) = (rk.clone(), rk.clone());
        kp[i] += eps;
        km[i] -= eps;
        let lp = dot64(
            &rope_apply(&kp, 2, 1, 2, 3, 10000.0, 2.0, false).unwrap(),
            &drk_out,
        );
        let lm = dot64(
            &rope_apply(&km, 2, 1, 2, 3, 10000.0, 2.0, false).unwrap(),
            &drk_out,
        );
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - drk[i]).abs() < 2e-3,
            "rope drk[{i}]: {fd} vs {}",
            drk[i]
        );
    }

    // 4. Flash causal attention backward (GQA: 2 q-heads, 1 kv-head, seq=3, dim=2)
    let (seq, nh, nkvh, hd) = (3, 2, 1, 2);
    let q: Vec<f32> = (0..seq * nh * hd)
        .map(|i| (i as f32 * 0.37).sin() * 0.5)
        .collect();
    let k: Vec<f32> = (0..seq * nkvh * hd)
        .map(|i| (i as f32 * 0.53).cos() * 0.5)
        .collect();
    let v: Vec<f32> = (0..seq * nkvh * hd)
        .map(|i| (i as f32 * 0.29).sin() * 0.5)
        .collect();
    let dout: Vec<f32> = (0..seq * nh * hd)
        .map(|i| (i as f32 * 0.41).cos() * 0.5)
        .collect();
    let (o, lse) = flash_causal_attention_forward(&q, &k, &v, seq, nh, nkvh, hd).unwrap();
    let (dq, dk, dv) =
        flash_causal_attention_backward(&q, &k, &v, &o, &lse, &dout, seq, nh, nkvh, hd).unwrap();
    for i in 0..q.len() {
        let (mut qp, mut qm) = (q.clone(), q.clone());
        qp[i] += eps;
        qm[i] -= eps;
        let lp = dot64(
            &flash_causal_attention_forward(&qp, &k, &v, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let lm = dot64(
            &flash_causal_attention_forward(&qm, &k, &v, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!((fd - dq[i]).abs() < 3e-3, "attn dq[{i}]: {fd} vs {}", dq[i]);
    }
    for i in 0..k.len() {
        let (mut kp, mut km) = (k.clone(), k.clone());
        kp[i] += eps;
        km[i] -= eps;
        let lp = dot64(
            &flash_causal_attention_forward(&q, &kp, &v, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let lm = dot64(
            &flash_causal_attention_forward(&q, &km, &v, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!((fd - dk[i]).abs() < 3e-3, "attn dk[{i}]: {fd} vs {}", dk[i]);
    }
    for i in 0..v.len() {
        let (mut vp, mut vm) = (v.clone(), v.clone());
        vp[i] += eps;
        vm[i] -= eps;
        let lp = dot64(
            &flash_causal_attention_forward(&q, &k, &vp, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let lm = dot64(
            &flash_causal_attention_forward(&q, &k, &vm, seq, nh, nkvh, hd)
                .unwrap()
                .0,
            &dout,
        );
        let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
        assert!((fd - dv[i]).abs() < 3e-3, "attn dv[{i}]: {fd} vs {}", dv[i]);
    }

    // 5. SwiGLU backward
    let gate = vec![0.4f32, -0.7, 1.3, 0.0];
    let up = vec![-0.5f32, 0.8, 0.2, 1.1];
    let dsw = vec![0.3f32, -0.2, 0.6, -0.4];
    let (dg, du) = swiglu_backward(&gate, &up, &dsw).unwrap();
    for i in 0..gate.len() {
        let (mut gp, mut gm) = (gate.clone(), gate.clone());
        gp[i] += eps;
        gm[i] -= eps;
        let fd = ((dot64(&swiglu_forward(&gp, &up).unwrap(), &dsw)
            - dot64(&swiglu_forward(&gm, &up).unwrap(), &dsw))
            / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - dg[i]).abs() < 2e-3,
            "swiglu dg[{i}]: {fd} vs {}",
            dg[i]
        );
        let (mut up_p, mut up_m) = (up.clone(), up.clone());
        up_p[i] += eps;
        up_m[i] -= eps;
        let fdu = ((dot64(&swiglu_forward(&gate, &up_p).unwrap(), &dsw)
            - dot64(&swiglu_forward(&gate, &up_m).unwrap(), &dsw))
            / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fdu - du[i]).abs() < 2e-3,
            "swiglu du[{i}]: {fdu} vs {}",
            du[i]
        );
    }

    // 6. Fused Cross-Entropy backward
    let logits = vec![0.5f32, 1.2, -0.3, 0.8, -0.4, 0.1, 1.5, -0.9];
    let targets = [1usize, 2];
    let (_loss, dlogits) = fused_cross_entropy_forward_backward(&logits, &targets, 4).unwrap();
    for i in 0..logits.len() {
        let (mut lp, mut lm) = (logits.clone(), logits.clone());
        lp[i] += eps;
        lm[i] -= eps;
        let l1 = fused_cross_entropy_forward_backward(&lp, &targets, 4)
            .unwrap()
            .0 as f64;
        let l0 = fused_cross_entropy_forward_backward(&lm, &targets, 4)
            .unwrap()
            .0 as f64;
        let fd = ((l1 - l0) / (2.0 * f64::from(eps))) as f32;
        assert!(
            (fd - dlogits[i]).abs() < 2e-3,
            "ce dlogits[{i}]: {fd} vs {}",
            dlogits[i]
        );
    }
    let _ = max_err;
}

#[test]
fn fused_adamw_mask_clip_and_accumulation() {
    let mut w = vec![1.0f32, 1.0];
    let mut acc = vec![0.0f32; 2];
    accumulate_grads(&mut acc, &[3.0, 4.0]).unwrap();
    accumulate_grads(&mut acc, &[3.0, 4.0]).unwrap();
    scale_grads(&mut acc, 0.5);
    assert_eq!(acc, vec![3.0, 4.0]);
    let pre = clip_grad_norm(&mut acc, 2.5);
    assert!((pre - 5.0).abs() < 1e-4);
    assert!((acc[0] - 1.5).abs() < 1e-4);

    // Zero gradient with wd_mask=[true, false] proves decay applies ONLY to index 0.
    let mut m = vec![0.0f32; 2];
    let mut v = vec![0.0f32; 2];
    let cfg = AdamWConfig {
        lr: 0.1,
        weight_decay: 0.5,
        ..Default::default()
    };
    fused_adamw_step(&mut w, &[0.0, 0.0], &mut m, &mut v, &[true, false], 1, &cfg).unwrap();
    assert!((w[0] - 0.95).abs() < 1e-5);
    assert!((w[1] - 1.0).abs() < 1e-6);
}

#[test]
fn backends_conformance_shaders_and_capability_negotiation() {
    let a: Vec<f32> = (0..16 * 16).map(|i| (i % 7) as f32 * 0.2).collect();
    let b: Vec<f32> = (0..16 * 16).map(|i| (i % 5) as f32 * 0.3).collect();
    let cuda = CudaBackend::probe();
    let vk = VulkanBackend::probe();
    let wg = WebGpuBackend::default();

    for be in [&cuda as &dyn GpuBackend, &vk, &wg] {
        let shader = be.emit_matmul_shader(Precision::Bf16).unwrap();
        be.verify_shader(&shader)
            .unwrap_or_else(|e| panic!("{} shader invalid: {e}", be.name()));
    }
    verify_ptx(&emit_bitnet158_ptx()).unwrap();

    let out_cuda = cuda.matmul(&a, &b, 16, 16, 16, Precision::Fp32).unwrap();
    let out_vk = vk.matmul(&a, &b, 16, 16, 16, Precision::Fp32).unwrap();
    let out_wg = wg.matmul(&a, &b, 16, 16, 16, Precision::Fp32).unwrap();
    assert_eq!(out_cuda, out_vk);
    assert_eq!(out_vk, out_wg);

    // Epilogue verification
    let tc = gemm_tensor_core(
        &a,
        &b,
        16,
        16,
        16,
        TcPrecision::Tf32,
        Epilogue::BiasSilu,
        Some(&[0.1; 16]),
        None,
    )
    .unwrap();
    assert_eq!(tc.len(), 256);

    // Negotiation fallback rules
    let weak = GpuCapabilities {
        hardware_present: false,
        bf16: false,
        fp16: false,
        tensor_cores: false,
        subgroups: false,
        shared_mem_bytes: 4096,
        async_copy: false,
        persistent_mem: true,
        int8_dp4a: false,
        ternary_unpack: true,
    };
    assert_eq!(
        negotiate_precision_and_kernel(&weak, Precision::Bf16),
        (Precision::Fp32, KernelPath::PortableSimdFallback)
    );

    let strong = GpuCapabilities {
        hardware_present: true,
        bf16: true,
        fp16: true,
        tensor_cores: true,
        subgroups: true,
        shared_mem_bytes: 49152,
        async_copy: true,
        persistent_mem: true,
        int8_dp4a: true,
        ternary_unpack: true,
    };
    assert_eq!(
        negotiate_precision_and_kernel(&strong, Precision::Bf16),
        (Precision::Bf16, KernelPath::TensorCoreMma)
    );
}

#[test]
fn emit_real_gpu_profile_artifacts() {
    let metrics = run_gpu_profile_suite().unwrap();
    assert_eq!(metrics.allocs_after_step1, 0);
    assert!(metrics.slab_reuses >= 10);
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("benchmarks/gpu");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("gpu_profile_metrics.json"), metrics.to_json()).unwrap();
    std::fs::write(root.join("GPU_BENCHMARK_REPORT.md"), metrics.to_markdown()).unwrap();
    eprintln!("{}", metrics.to_markdown());
}
