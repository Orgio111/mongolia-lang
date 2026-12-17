//! N27: bounded, deterministic public-API checks. No external model or source files.
use mn_core::{
    engine,
    frontend::{self, project::Sources},
    model_format::{read_model, write_model, MnmfError, Model, TensorRecord, ARCH_NEXUS},
    simd::*,
};

fn fixture() -> Model {
    Model {
        architecture: ARCH_NEXUS.into(),
        tensors: vec![TensorRecord {
            name: "w".into(),
            shape: vec![1, 3],
            data: vec![-0.0, 1.25, -3.5],
        }],
    }
}

#[test]
fn model_round_trip_and_integrity() {
    let model = fixture();
    let bytes = write_model(&model).unwrap();
    let decode = |b: &[u8]| read_model(b, &[ARCH_NEXUS]);
    let decoded = decode(&bytes).unwrap();
    assert_eq!(decoded, model);
    assert_eq!(write_model(&decoded).unwrap(), bytes);
    assert!(matches!(
        read_model(&bytes, &["other"]),
        Err(MnmfError::UnknownArchitecture(_))
    ));
    for end in 0..bytes.len() {
        assert!(decode(&bytes[..end]).is_err(), "prefix {end}");
        let mut changed = bytes.clone();
        changed[end] ^= 1;
        assert_eq!(
            decode(&changed),
            Err(MnmfError::ChecksumMismatch),
            "byte {end}"
        );
    }
}

// Repair the footer so the reader actually checks the v1 fields under test.
fn reseal(bytes: &mut [u8]) {
    let (body, footer) = bytes.split_at_mut(bytes.len() - 4);
    let mut crc = u32::MAX;
    for &byte in body.iter() {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    footer.copy_from_slice(&(!crc).to_le_bytes());
}

#[test]
fn model_rejects_invalid_fields_with_valid_crc() {
    let bytes = write_model(&fixture()).unwrap();
    let name = 12 + ARCH_NEXUS.len() + 4 + 4;
    let dtype = name + 1;
    let offset = dtype + 1 + 2 + 16;
    for (at, value) in [
        (12, 255),
        (name, 255),
        (dtype, 1),
        (dtype + 1, 3),
        (offset + 7, 255),
        (offset + 8, 1),
    ] {
        let mut changed = bytes.clone();
        changed[at] = value;
        reseal(&mut changed);
        let result = read_model(&changed, &[ARCH_NEXUS]);
        assert!(
            matches!(result, Err(MnmfError::InvalidDirectory(_))),
            "byte {at}: {result:?}"
        );
    }
}

#[test]
fn model_writer_rejects_inconsistent_records() {
    for shape in [vec![2], vec![1, 1, 3], vec![u64::MAX, 2]] {
        let mut m = fixture();
        m.tensors[0].shape = shape;
        assert!(write_model(&m).is_err());
    }
    let mut m = fixture();
    m.tensors.push(m.tensors[0].clone());
    assert!(write_model(&m).is_err());
}

#[test]
fn packed_byte_domains() {
    for byte in 0..=u8::MAX {
        let pair = [(byte & 15) as i8 - 8, (byte >> 4) as i8 - 8];
        assert_eq!(unpack_int4(&[byte], 2).unwrap(), pair);
        assert_eq!(pack_int4(&pair).unwrap(), [byte]);
        for n in 1..=4 {
            let lanes: Vec<_> = (0..n).map(|i| ((byte >> (2 * i)) & 3) as i8 - 1).collect();
            let decoded = unpack_ternary(&[byte], n);
            let dot = dot_ternary(&[byte], &[1.; 4][..n]);
            if lanes.contains(&2) {
                assert!(decoded.is_err() && dot.is_err(), "byte {byte}, n={n}");
            } else {
                assert_eq!(decoded.unwrap(), lanes);
                assert_eq!(dot.unwrap(), f32::from(lanes.iter().sum::<i8>()));
                assert_eq!(
                    unpack_ternary(&pack_ternary(&lanes).unwrap(), n).unwrap(),
                    lanes
                );
            }
        }
    }
}

#[test]
fn packed_invalid_inputs_and_odd_tail() {
    assert_eq!(pack_int4(&[-8, 7, 0]).unwrap(), [0xf0, 0x88]);
    for code in [-9, 8] {
        assert!(pack_int4(&[code]).is_err());
    }
    for code in [-2, 2] {
        assert!(pack_ternary(&[code]).is_err());
    }
    for n in 1usize..=33 {
        assert!(unpack_int4(&[0; 16][..(n - 1) / 2], n).is_err());
        assert!(unpack_ternary(&[0; 8][..(n - 1) / 4], n).is_err());
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(quantize_ternary_grouped(&[bad], 1, 1, 1, 1e-6).is_err());
    }
    assert!(quantize_ternary_grouped(&[0.], 1, 1, 0, 1e-6).is_err());
    assert!(matvec_ternary_grouped(&[0], &[], 1, 1, 1, &[1.]).is_err());
}

#[test]
fn packed_groups_cross_row_and_byte_boundaries() {
    for cols in 1..=9 {
        let m: Vec<_> = (0..3 * cols).map(|i| (i % 7) as f32 - 3.).collect();
        let x: Vec<_> = (0..cols).map(|i| i as f32 - 2.).collect();
        for group in [1, 3, 4, 7] {
            let (p, s) = quantize_ternary_grouped(&m, 3, cols, group, 1e-6).unwrap();
            let codes = unpack_ternary(&p, m.len()).unwrap();
            let y = matvec_ternary_grouped(&p, &s, 3, cols, group, &x).unwrap();
            assert_eq!(y.len(), 3);
            for (row, actual) in y.iter().enumerate() {
                let expected: f32 = (0..cols)
                    .map(|j| {
                        let i = row * cols + j;
                        f32::from(codes[i]) * s[i / group] * x[j]
                    })
                    .sum();
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{cols}/{group}/{row}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn frontend_errors_have_stable_utf8_spans() {
    for src in [
        "fn main(){print(🙂);}",
        "функц main(){хэвлэх(1+);}",
        "fn main(){print(\"Монгол",
        "fn main(){let тоо=;}",
        "fn main(){print(1);",
    ] {
        let err = frontend::parse(src).unwrap_err();
        let again = frontend::parse(src).unwrap_err();
        assert!(!err.code.is_empty());
        assert_eq!(err.code, again.code);
        let span = err.span.start..err.span.end;
        assert_eq!(span, again.span.start..again.span.end);
        assert!(src.get(span).is_some(), "{src}: {err:?}");
    }
}

#[test]
fn bilingual_validation_rejects_unknown_names() {
    let code = |src: &str| {
        let p = frontend::parse(src).unwrap();
        let e = engine::validate(&p).err().expect("undefined name");
        assert_eq!(src.get(e.span.start..e.span.end), Some("үлмэдэх"));
        e.code
    };
    assert_eq!(
        code("fn main(){print(үлмэдэх);}"),
        code("функц main(){хэвлэх(үлмэдэх);}")
    );
}

fn observations(bytes: &[u8], t: usize) -> Vec<f64> {
    let src = format!(
        "import std::collections as c; import std::ai::patcher as p;
        import std::ai::memory as m; import std::ai::bitlinear as b;
        fn main(){{let v=c::vector({bytes:?}); print(p::surprise(v,{t}));
        print(m::count_in_window(v,{t},256,1)); print(b::logit(v,{t},1.0,-1.0));}}"
    );
    let p = Sources::default()
        .parse(src, |path| Err(format!("unexpected module {path}")))
        .unwrap();
    let checked = engine::validate(&p).unwrap();
    let out = checked.run().unwrap();
    assert_eq!(
        out,
        checked
            .mir()
            .unwrap()
            .compile(false)
            .unwrap()
            .run()
            .unwrap()
    );
    let values: Vec<f64> = out.lines().map(|s| s.parse().unwrap()).collect();
    assert_eq!(values.len(), 3);
    assert!(values.iter().all(|v| v.is_finite()));
    values
}

#[test]
fn future_replacement_and_extension_preserve_prefix() {
    let bytes = [0, 1, 1, 0, 1, 0, 0, 1];
    for t in 1..bytes.len() - 1 {
        let prefix = &bytes[..=t];
        let expected = observations(prefix, t);
        assert_eq!(expected[1], f64::from(prefix.iter().sum::<u8>()));
        assert_eq!(observations(&bytes, t), expected, "extension at {t}");
        let mut changed = bytes;
        for b in &mut changed[t + 1..] {
            *b ^= 1;
        }
        assert_eq!(observations(&changed, t), expected, "replacement at {t}");
    }
}
