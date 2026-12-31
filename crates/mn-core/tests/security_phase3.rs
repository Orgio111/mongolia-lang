//! Phase 3 security regression tests: host capabilities (VXN-073), MNBC/MNMF cryptographic
//! authentication envelopes (VXN-075), and cooperative runtime cancellation (VXN-091).

use mn_core::{
    auth::{
        hmac_sha256, seal_mnbc, seal_mnmf, sha256, verify_and_decode_mnbc, verify_and_read_mnmf,
        AuthError, ReplayGuard,
    },
    engine::{
        cap_mkdir, cap_read, cap_remove, cap_write, machine::Limits, validate, with_capability,
        CancelToken, CapabilityToken, HostApiPermissions,
    },
    frontend::{self, Span},
    model_format::{self, Model, TensorRecord, ARCH_NEXUS},
};
use std::{
    fs, thread,
    time::{Duration, Instant},
};

#[test]
fn host_capability_isolation_revocation_expiry_and_permissions() {
    let dir = std::env::temp_dir().join(format!("mn-cap-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("hello.txt"), b"secret-ok").unwrap();
    let span = Span::default();

    // Read-only capability for VM 1
    let ro = CapabilityToken::new(1, &dir, HostApiPermissions::default(), None).unwrap();
    with_capability(1, &ro, || {
        let data = cap_read("hello.txt", &span)?;
        assert_eq!(data, b"secret-ok");
        assert_eq!(
            cap_write("w.txt", b"x", &span).unwrap_err().code,
            "E_CAPABILITY"
        );
        assert_eq!(
            cap_remove("hello.txt", &span).unwrap_err().code,
            "E_CAPABILITY"
        );
        assert_eq!(cap_mkdir("sub", &span).unwrap_err().code, "E_CAPABILITY");
        Ok(())
    })
    .unwrap();

    // After guard drop, VM 1 capability must NOT leak into VM 2 on the same thread.
    assert_eq!(cap_read("hello.txt", &span).unwrap_err().code, "E_IO");

    // Wrong VM ID fails closed.
    assert_eq!(
        with_capability(2, &ro, || cap_read("hello.txt", &span))
            .unwrap_err()
            .code,
        "E_CAPABILITY"
    );

    // Revoked token fails closed across threads.
    let ro_clone = ro.clone();
    let handle = thread::spawn(move || {
        ro_clone.revoke();
    });
    handle.join().unwrap();
    assert_eq!(
        with_capability(1, &ro, || cap_read("hello.txt", &span))
            .unwrap_err()
            .code,
        "E_CAPABILITY"
    );

    // Expired token fails closed.
    let expired = CapabilityToken::new(
        7,
        &dir,
        HostApiPermissions::read_write(1024),
        Some(Instant::now() - Duration::from_secs(1)),
    )
    .unwrap();
    assert_eq!(
        with_capability(7, &expired, || cap_read("hello.txt", &span))
            .unwrap_err()
            .code,
        "E_CAPABILITY"
    );

    // Read-write token works inside scope and respects max_file_bytes.
    let rw = CapabilityToken::new(9, &dir, HostApiPermissions::read_write(8), None).unwrap();
    with_capability(9, &rw, || {
        cap_write("ok.txt", b"12345678", &span)?;
        assert_eq!(
            cap_write("big.txt", b"123456789", &span).unwrap_err().code,
            "E_IO"
        );
        Ok(())
    })
    .unwrap();

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mnbc_and_mnmf_cryptographic_auth_and_replay_protection() {
    // Known SHA-256 vector ("abc").
    let abc_hash = sha256(b"abc");
    assert_eq!(
        abc_hash,
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad
        ]
    );
    assert_eq!(hmac_sha256(b"key", b"msg").len(), 32);

    let key = b"vxnqr-034-test-hmac-key-32-bytes";
    let nonce = [7u8; 16];

    // Seal & verify MNBC bytecode.
    let prog = frontend::parse("fn main() { print(42); }").unwrap();
    let checked = validate(&prog).unwrap();
    let wire = checked
        .mir()
        .unwrap()
        .compile(true)
        .unwrap()
        .encode()
        .unwrap();
    let env = seal_mnbc(&wire, 19, "release=test", 10, nonce, key).unwrap();

    let mut guard = ReplayGuard::new(5, 16);
    let exe = verify_and_decode_mnbc(
        &env,
        key,
        Some("release=test"),
        1024 * 1024,
        Some(&mut guard),
    )
    .unwrap();
    assert_eq!(exe.run().unwrap(), "42\n");

    // Replay rejected.
    assert_eq!(
        verify_and_decode_mnbc(
            &env,
            key,
            Some("release=test"),
            1024 * 1024,
            Some(&mut guard)
        )
        .err(),
        Some(AuthError::ReplayDetected)
    );

    // Wrong metadata rejected.
    assert_eq!(
        verify_and_decode_mnbc(&env, key, Some("release=prod"), 1024 * 1024, None).err(),
        Some(AuthError::MetadataMismatch)
    );

    // Tampered 1 byte rejected.
    let mut tampered = env.clone();
    tampered[20] ^= 0x01;
    assert_eq!(
        verify_and_decode_mnbc(&tampered, key, None, 1024 * 1024, None).err(),
        Some(AuthError::MacInvalid)
    );

    // Wrong key rejected.
    assert_eq!(
        verify_and_decode_mnbc(&env, b"wrong-key", None, 1024 * 1024, None).err(),
        Some(AuthError::MacInvalid)
    );

    // Oversized payload rejected before decode.
    assert!(matches!(
        verify_and_decode_mnbc(&env, key, None, 4, None),
        Err(AuthError::OversizedPayload { .. })
    ));

    // Stale epoch rejected.
    let stale = seal_mnbc(&wire, 19, "old", 1, [9u8; 16], key).unwrap();
    assert!(matches!(
        verify_and_decode_mnbc(&stale, key, None, 1024 * 1024, Some(&mut guard)),
        Err(AuthError::StaleEpoch { .. })
    ));

    // Truncated envelope rejected.
    assert_eq!(
        verify_and_decode_mnbc(&env[..10], key, None, 1024 * 1024, None).err(),
        Some(AuthError::Truncated)
    );

    // Seal & verify MNMF model.
    let model = Model {
        architecture: ARCH_NEXUS.to_string(),
        tensors: vec![TensorRecord {
            name: "w".into(),
            shape: vec![2, 2],
            data: vec![1.0, 2.0, 3.0, 4.0],
        }],
    };
    let raw_mnmf = model_format::write_model(&model).unwrap();
    assert!(model_format::read_model_bounded(&raw_mnmf, &[ARCH_NEXUS], 8).is_err());
    let menv = seal_mnmf(&raw_mnmf, "model=nexus", 10, [3u8; 16], key).unwrap();
    let back = verify_and_read_mnmf(&menv, key, &[ARCH_NEXUS], 1024 * 1024, None).unwrap();
    assert_eq!(back, model);
}

#[test]
fn runtime_cancellation_deadline_and_clean_reuse() {
    let loop_src = "fn main() { let mut i = 0; while i < 500000 { i = i + 1; } print(i); }";
    let fast_src = "fn main() { print(7 + 8); }";
    let lp = frontend::parse(loop_src).unwrap();
    let lchk = validate(&lp).unwrap();
    let lexe = lchk.mir().unwrap().compile(true).unwrap();

    // Repeated cancellation safety (10 consecutive cancelled/deadline runs) in AST & VM.
    for _ in 0..10 {
        let tok_now = CancelToken::new();
        tok_now.cancel();
        assert_eq!(
            lchk.run_with_cancel(&tok_now).unwrap_err().code,
            "E_CANCELLED"
        );
        assert_eq!(
            lexe.execute_with_cancel(Limits::default(), &tok_now)
                .unwrap_err()
                .error
                .code,
            "E_CANCELLED"
        );
    }

    // Wall-clock timeout stops loop promptly in both AST interpreter and bytecode VM.
    let t_ast = CancelToken::with_timeout(Duration::from_millis(20));
    let err_ast = lchk.run_with_cancel(&t_ast).unwrap_err();
    assert!(
        err_ast.code == "E_TIMEOUT" || err_ast.code == "E_LIMIT",
        "{err_ast:?}"
    );

    let t_vm = CancelToken::with_timeout(Duration::from_millis(20));
    let err_vm = lexe
        .execute_with_cancel(Limits::default(), &t_vm)
        .unwrap_err()
        .error;
    assert!(
        err_vm.code == "E_TIMEOUT" || err_vm.code == "E_LIMIT",
        "{err_vm:?}"
    );

    // Clean reuse after cancellation.
    let fp = frontend::parse(fast_src).unwrap();
    let fchk = validate(&fp).unwrap();
    let fexe = fchk.mir().unwrap().compile(true).unwrap();
    let ok_tok = CancelToken::new();
    assert_eq!(fchk.run_with_cancel(&ok_tok).unwrap(), "15\n");
    assert_eq!(
        fexe.execute_with_cancel(Limits::default(), &ok_tok)
            .unwrap()
            .0,
        "15\n"
    );
}

#[test]
fn spawned_thread_cancellation_no_deadlock() {
    let src = r#"
fn main() {
    spawn {
        let mut i = 0;
        while i < 500000 {
            i = i + 1;
        }
        print(i);
    }
}
"#;
    let prog = frontend::parse(src).unwrap();
    let checked = validate(&prog).unwrap();
    let exe = checked.mir().unwrap().compile(true).unwrap();

    // AST interpreter cancels blocked spawned thread promptly via inherited CancelToken.
    let tok_ast = CancelToken::new();
    let tok_ast_bg = tok_ast.clone();
    let t0 = Instant::now();
    let bg = thread::spawn(move || {
        thread::sleep(Duration::from_millis(40));
        tok_ast_bg.cancel();
    });
    let err_ast = checked.run_with_cancel(&tok_ast).unwrap_err();
    bg.join().unwrap();
    assert_eq!(err_ast.code, "E_CANCELLED");
    assert!(t0.elapsed() < Duration::from_secs(2));

    // Bytecode VM cancels blocked spawned thread promptly via inherited CancelToken.
    let tok_vm = CancelToken::new();
    let tok_vm_bg = tok_vm.clone();
    let t1 = Instant::now();
    let bg2 = thread::spawn(move || {
        thread::sleep(Duration::from_millis(40));
        tok_vm_bg.cancel();
    });
    let err_vm = exe
        .execute_with_cancel(Limits::default(), &tok_vm)
        .unwrap_err()
        .error;
    bg2.join().unwrap();
    assert_eq!(err_vm.code, "E_CANCELLED");
    assert!(t1.elapsed() < Duration::from_secs(2));
}
