//! Phase 5 E02/E04 (VXN-076): GPU RAII slab pool lifecycle, cross-device isolation,
//! stream/event ordering, cancellation, OOM recovery, BF16/FP16 parity, and
//! ResidentTensorDyn multi-op chaining tests (host-verified on CPU; no live GPU claimed).

use mn_core::{
    engine::{
        gpu_contract::{
            negotiate, GpuAllocError, GpuCapabilities, GpuStream, KernelRequirement, Mng3SlabPool,
            ResidentTensorDyn, ScopedDeviceBuffer,
        },
        CancelToken,
    },
    simd,
};
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Arc, Mutex},
    thread,
};

#[test]
fn raii_scoped_buffer_releases_on_normal_and_panic_paths() {
    let pool = Arc::new(Mutex::new(Mng3SlabPool::new_on_device(0, 4096)));

    {
        let buf = ScopedDeviceBuffer::alloc(Arc::clone(&pool), 500, 1).unwrap();
        assert_eq!(buf.handle().unwrap().device_id, 0);
        assert_eq!(buf.stream_id(), 1);
        assert_eq!(pool.lock().unwrap().stats().active_bytes, 512);
    }
    assert_eq!(pool.lock().unwrap().stats().active_bytes, 0);

    // Panic path must still release slab via Drop.
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _buf = ScopedDeviceBuffer::alloc(Arc::clone(&pool), 1000, 2).unwrap();
        panic!("simulated kernel failure");
    }));
    assert!(res.is_err());
    assert_eq!(pool.lock().unwrap().stats().active_bytes, 0);
}

#[test]
fn slab_pool_1000_step_zero_churn_double_free_oom_and_cross_device() {
    let mut dev0 = Mng3SlabPool::new_on_device(0, 4096);
    let mut dev1 = Mng3SlabPool::new_on_device(1, 4096);

    for step in 1..=1000 {
        dev0.begin_step();
        let a = dev0.alloc(512).unwrap();
        let b = dev0.alloc(1024).unwrap();
        dev0.release(a).unwrap();
        dev0.release(b).unwrap();
        let stats = dev0.end_step();
        if step == 1 {
            assert_eq!(stats.step_new_slab_allocations, 2);
        } else {
            assert_eq!(stats.step_new_slab_allocations, 0, "churn at step {step}");
        }
    }

    // Cross-device release must fail closed.
    let h1 = dev1.alloc(256).unwrap();
    assert!(matches!(
        dev0.release(h1),
        Err(GpuAllocError::CrossDeviceMisuse {
            expected: 0,
            actual: 1
        })
    ));
    dev1.release(h1).unwrap();

    // Double free and invalid handle must fail closed.
    let h0 = dev0.alloc(256).unwrap();
    dev0.release(h0).unwrap();
    assert!(matches!(
        dev0.release(h0),
        Err(GpuAllocError::DoubleFree(_))
    ));
    assert!(matches!(
        dev0.release(mn_core::engine::gpu_contract::SlabHandle {
            id: 999_999,
            class_bytes: 256,
            device_id: 0,
        }),
        Err(GpuAllocError::InvalidHandle(999_999))
    ));

    // OOM triggers eviction, rejects over-budget, and recovers cleanly after release.
    let big = dev0.alloc(4096).unwrap();
    assert!(matches!(
        dev0.alloc(256),
        Err(GpuAllocError::OutOfVram { .. })
    ));
    dev0.release(big).unwrap();
    let ok = dev0.alloc(256).unwrap();
    dev0.release(ok).unwrap();
}

#[test]
fn stream_event_ordering_cross_device_and_resident_tensor_chain() {
    let mut s0 = GpuStream::new(10, 0);
    let mut s1 = GpuStream::new(20, 1);
    let ev0 = s0.record().unwrap();
    let ev1 = s1.record().unwrap();
    assert_eq!(ev0.seq, 1);
    s0.wait_event(ev0).unwrap();
    assert!(matches!(
        s0.wait_event(ev1),
        Err(GpuAllocError::CrossDeviceMisuse {
            expected: 0,
            actual: 1
        })
    ));
    s0.destroy();
    assert!(matches!(s0.record(), Err(GpuAllocError::StreamError(_))));
    assert!(matches!(
        s0.wait_event(ev0),
        Err(GpuAllocError::StreamError(_))
    ));

    let pool0 = Arc::new(Mutex::new(Mng3SlabPool::new_on_device(0, 16 * 1024)));
    let pool1 = Arc::new(Mutex::new(Mng3SlabPool::new_on_device(1, 16 * 1024)));
    let a = ResidentTensorDyn::from_host(Arc::clone(&pool0), vec![2, 3], vec![1.0; 6], 1).unwrap();
    let b = ResidentTensorDyn::from_host(Arc::clone(&pool0), vec![2, 3], vec![2.5; 6], 1).unwrap();
    let c = a.add_checked(&b, Arc::clone(&pool0), 1, None).unwrap();
    let d = c.add_checked(&a, Arc::clone(&pool0), 1, None).unwrap();
    assert_eq!(d.to_host(), &[4.5; 6]);

    // Cancelled execution fails closed.
    let cancel = CancelToken::new();
    cancel.cancel();
    assert!(matches!(
        a.add_checked(&b, Arc::clone(&pool0), 1, Some(&cancel)),
        Err(GpuAllocError::Cancelled)
    ));

    // Cross-device ResidentTensorDyn add rejected.
    let other_dev =
        ResidentTensorDyn::from_host(Arc::clone(&pool1), vec![2, 3], vec![1.0; 6], 2).unwrap();
    assert!(matches!(
        a.add_checked(&other_dev, Arc::clone(&pool0), 1, None),
        Err(GpuAllocError::CrossDeviceMisuse {
            expected: 0,
            actual: 1
        })
    ));

    // Overflow and zero-shape rejected before allocation.
    assert!(matches!(
        ResidentTensorDyn::from_host(Arc::clone(&pool0), vec![0, 4], vec![], 1),
        Err(GpuAllocError::ZeroSize)
    ));
    assert!(matches!(
        ResidentTensorDyn::from_host(Arc::clone(&pool0), vec![usize::MAX, 2], vec![], 1),
        Err(GpuAllocError::ArithmeticOverflow)
    ));

    drop(other_dev);
    drop(d);
    drop(c);
    drop(b);
    drop(a);
    assert_eq!(pool0.lock().unwrap().stats().active_bytes, 0);
    assert_eq!(pool1.lock().unwrap().stats().active_bytes, 0);
}

#[test]
fn concurrent_pool_stress_and_precision_negotiation() {
    let pool = Arc::new(Mutex::new(Mng3SlabPool::new_on_device(0, 1024 * 1024)));
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let p = Arc::clone(&pool);
            thread::spawn(move || {
                for _ in 0..100 {
                    let b = ScopedDeviceBuffer::alloc(Arc::clone(&p), 512, tid).unwrap();
                    assert_eq!(b.stream_id(), tid);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(pool.lock().unwrap().stats().active_bytes, 0);

    // Strict precision negotiation never silently downgrades BF16/FP16/Tensor Cores.
    let cpu = GpuCapabilities::cpu_reference(1024 * 1024);
    assert!(matches!(
        negotiate(
            &cpu,
            &KernelRequirement {
                name: "bf16_gemm".into(),
                require_bf16: true,
                allow_cpu_fallback: true,
                ..Default::default()
            }
        ),
        mn_core::engine::gpu_contract::CapabilityVerdict::Rejected {
            code: "E_GPU_CAP",
            ..
        }
    ));
    assert!(matches!(
        negotiate(
            &cpu,
            &KernelRequirement {
                name: "fp16_gemm".into(),
                require_fp16: true,
                allow_cpu_fallback: true,
                ..Default::default()
            }
        ),
        mn_core::engine::gpu_contract::CapabilityVerdict::Rejected {
            code: "E_GPU_CAP",
            ..
        }
    ));
    assert!(matches!(
        negotiate(
            &cpu,
            &KernelRequirement {
                name: "tc_gemm".into(),
                require_tensor_cores: true,
                allow_cpu_fallback: false,
                ..Default::default()
            }
        ),
        mn_core::engine::gpu_contract::CapabilityVerdict::Rejected {
            code: "E_GPU_CAP",
            ..
        }
    ));

    // BF16 / FP16 reference quantization/dot parity.
    let x = [1.0f32, -2.0, 0.5, 4.0];
    let y = [2.0f32, 3.0, -4.0, 0.25];
    assert_eq!(
        simd::dot_bf16(&simd::quantize_bf16(&x), &simd::quantize_bf16(&y)).unwrap(),
        -5.0
    );
    assert_eq!(
        simd::dot_fp16(&simd::quantize_fp16(&x), &simd::quantize_fp16(&y)).unwrap(),
        -5.0
    );
}
