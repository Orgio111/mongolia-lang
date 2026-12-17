//! MNMF v2 (little endian), scalar NEXUS only. After magic and u32 version:
//! fixed architecture, u8 codec/rows/cols/group/scale count/code bytes,
//! low-lane-first two-bit codes, f32 scales, u32 step/cursor/offset,
//! f64 Adam m then v, and IEEE CRC32 over all preceding bytes.
//! Unpack is lossy for weights only. Unknown v1 side tensors are not discarded.
use crate::dataset::{crc32, MAX_DOCUMENTS};
use crate::nexus::{NexusState, ARCH, MAX_STEPS, PARAMS};
use mn_core::{model_format, simd};
use std::{fs, io::Read, path::Path};

const VERSION: u32 = 2;
const TERNARY: u8 = 1;
const CODES: usize = PARAMS.div_ceil(4);
const FIXED: usize = 8 + ARCH.len() + 6 + CODES + 12 + 16 * PARAMS + 4;
const MAX_PACKED: usize = FIXED + 4 * PARAMS;
const GROUP_ERROR: &str = "packed group must be an integer in 1..=11";

fn read(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err("expected a regular checkpoint within the size limit".into());
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() > limit {
        return Err("checkpoint exceeds size limit".into());
    }
    Ok(bytes)
}

fn encode(input: &[u8], group: usize) -> Result<Vec<u8>, String> {
    if !(1..=PARAMS).contains(&group) {
        return Err(GROUP_ERROR.into());
    }
    let state = NexusState::from_mnmf(input)?;
    // The legacy loader accepts extensions, but v2 has no extension section.
    if model_format::read_model(input, &[ARCH])
        .map_err(|e| e.to_string())?
        .tensors
        .len()
        != 6
    {
        return Err(
            "packed export requires exactly the six scalar NEXUS checkpoint tensors".into(),
        );
    }
    let weights: Vec<_> = state.weights.iter().map(|&w| w as f32).collect();
    let (codes, scales) =
        simd::quantize_ternary_grouped(&weights, PARAMS, 1, group, f32::from_bits(1))
            .map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(MAX_PACKED);
    bytes.extend(model_format::MAGIC);
    bytes.extend(VERSION.to_le_bytes());
    bytes.extend(ARCH.as_bytes());
    bytes.extend([
        TERNARY,
        PARAMS as u8,
        1,
        group as u8,
        scales.len() as u8,
        CODES as u8,
    ]);
    bytes.extend(codes);
    for scale in scales {
        bytes.extend(scale.to_le_bytes());
    }
    // from_mnmf has already bounded each counter.
    for counter in [
        state.step as u32,
        state.data_cursor as u32,
        state.data_offset as u32,
    ] {
        bytes.extend(counter.to_le_bytes());
    }
    for value in state.m.iter().chain(&state.v) {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(crc32(&bytes).to_le_bytes());
    Ok(bytes)
}

fn take<const N: usize>(cursor: &mut &[u8]) -> Result<[u8; N], String> {
    let (value, rest) = cursor
        .split_first_chunk::<N>()
        .ok_or("truncated packed checkpoint")?;
    *cursor = rest;
    Ok(*value)
}

fn decode(bytes: &[u8]) -> Result<(NexusState, usize), String> {
    if !(FIXED + 4..=MAX_PACKED).contains(&bytes.len()) {
        return Err("invalid packed checkpoint length".into());
    }
    let (mut body, checksum) = bytes
        .split_last_chunk::<4>()
        .ok_or("missing packed checksum")?;
    if crc32(body) != u32::from_le_bytes(*checksum) {
        return Err("packed MNMF checksum mismatch".into());
    }
    if &take::<4>(&mut body)? != model_format::MAGIC
        || u32::from_le_bytes(take(&mut body)?) != VERSION
        || take::<{ ARCH.len() }>(&mut body)? != ARCH.as_bytes()
    {
        return Err("expected packed MNMF v2 scalar NEXUS".into());
    }
    let [codec, rows, cols, group, count, len] = take(&mut body)?;
    let group = usize::from(group);
    if codec != TERNARY
        || rows as usize != PARAMS
        || cols != 1
        || !(1..=PARAMS).contains(&group)
        || count as usize != PARAMS.div_ceil(group)
        || len as usize != CODES
        || bytes.len() != FIXED + 4 * usize::from(count)
    {
        return Err("invalid packed ternary metadata or length".into());
    }
    let packed = take::<CODES>(&mut body)?;
    let codes = simd::unpack_ternary(&packed, PARAMS).map_err(|e| e.to_string())?;
    if simd::pack_ternary(&codes).map_err(|e| e.to_string())? != packed {
        return Err("nonzero packed ternary padding".into());
    }
    let mut weights = Vec::with_capacity(PARAMS);
    for block in codes.chunks(group) {
        let scale = f32::from_le_bytes(take(&mut body)?);
        if !scale.is_finite() || scale <= 0.0 {
            return Err("invalid packed ternary scale".into());
        }
        weights.extend(block.iter().map(|&c| f64::from(c) * f64::from(scale)));
    }
    let step = u64::from(u32::from_le_bytes(take(&mut body)?));
    let data_cursor = u32::from_le_bytes(take(&mut body)?) as usize;
    let data_offset = u32::from_le_bytes(take(&mut body)?) as usize;
    if step > MAX_STEPS || data_cursor >= MAX_DOCUMENTS || data_offset >= 1024 {
        return Err("invalid packed NEXUS counters".into());
    }
    let mut moments = || {
        (0..PARAMS)
            .map(|_| take(&mut body).map(f64::from_le_bytes))
            .collect::<Result<Vec<_>, _>>()
    };
    let state = NexusState {
        weights,
        m: moments()?,
        v: moments()?,
        step,
        data_cursor,
        data_offset,
    };
    state.validate()?;
    Ok((state, group))
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let (action, bytes, destination) = match args {
        [cmd, input, output, group] if cmd == "export" => {
            let group = group.parse::<usize>().map_err(|_| GROUP_ERROR)?;
            (cmd, encode(&read(input, 4096)?, group)?, Some(output))
        }
        [cmd, input] if cmd == "verify" => (cmd, read(input, MAX_PACKED)?, None),
        [cmd, input, output] if cmd == "unpack" => (cmd, read(input, MAX_PACKED)?, Some(output)),
        _ => return Err(
            "usage: mn-train packed export INPUT OUTPUT GROUP | verify INPUT | unpack INPUT OUTPUT"
                .into(),
        ),
    };
    let (state, group) = decode(&bytes)?;
    if let Some(output) = destination {
        let path = Path::new(output);
        if action == "export" {
            crate::save_checkpoint(path, &bytes, false)?;
        } else {
            crate::save_checkpoint(path, &state.to_mnmf()?, false)?;
        }
    }
    Ok(format!("packed {action} ok MNMF v2 scheme=ternary weights={PARAMS} group={group} payload_bytes={} file_bytes={}", CODES + 4 * PARAMS.div_ceil(group), bytes.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_groups_match_legacy_quantization_and_preserve_training_state() {
        let mut state = NexusState::new(42);
        state.update(&[0.25; PARAMS], 0.01).unwrap();
        state.data_cursor = 7;
        state.data_offset = 17;
        let input = state.to_mnmf().unwrap();
        assert!(decode(&input).is_err());
        for group in 1..=PARAMS {
            let packed = encode(&input, group).unwrap();
            assert_eq!(&packed[..8], b"MNMF\x02\0\0\0");
            assert_eq!(packed.len(), FIXED + 4 * PARAMS.div_ceil(group));
            assert!(NexusState::from_mnmf(&packed).is_err());
            let (out, actual) = decode(&packed).unwrap();
            assert_eq!(actual, group);
            let q = crate::posttrain::quantize_weights(
                &state.weights,
                PARAMS,
                1,
                crate::posttrain::QuantScheme::Ternary,
                group,
            )
            .unwrap();
            let mut expected = state.clone();
            expected.weights = q.dequantized;
            assert_eq!(out.to_mnmf().unwrap(), expected.to_mnmf().unwrap());
        }
        for group in [0, PARAMS + 1, usize::MAX] {
            assert!(encode(&input, group).is_err());
        }
    }

    #[test]
    fn rejects_corruption_even_with_repaired_crc() {
        let original = encode(&NexusState::new(1).to_mnmf().unwrap(), 4).unwrap();
        for end in 0..original.len() {
            assert!(decode(&original[..end]).is_err());
        }
        let mut stale = original.clone();
        stale[30] ^= 1;
        assert!(decode(&stale).unwrap_err().contains("checksum"));
        let reject = |offset: usize, replacement: &[u8]| {
            let mut bytes = original.clone();
            bytes[offset..offset + replacement.len()].copy_from_slice(replacement);
            let end = bytes.len() - 4;
            let crc = crc32(&bytes[..end]);
            bytes[end..].copy_from_slice(&crc.to_le_bytes());
            assert!(decode(&bytes).is_err(), "offset {offset}");
        };
        let meta = 8 + ARCH.len();
        for offset in [
            0,
            4,
            8,
            meta,
            meta + 1,
            meta + 2,
            meta + 3,
            meta + 4,
            meta + 5,
        ] {
            reject(offset, &[0]);
        }
        let codes = meta + 6;
        reject(codes, &[3]);
        reject(codes + 2, &[0x40]);
        let scales = codes + CODES;
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            reject(scales, &bad.to_le_bytes());
        }
        let counters = scales + 12;
        for offset in [counters, counters + 4, counters + 8] {
            reject(offset, &u32::MAX.to_le_bytes());
        }
        reject(counters + 12, &f64::NAN.to_le_bytes());
        reject(counters + 12 + 8 * PARAMS, &(-1f64).to_le_bytes());
    }

    #[test]
    fn commands_publish_exclusively() {
        let dir = std::env::temp_dir().join(format!("mn-packed-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = |name: &str| dir.join(name).to_str().unwrap().to_owned();
        let input = path("input");
        let packed = path("packed");
        let output = path("output");
        fs::write(&input, NexusState::new(3).to_mnmf().unwrap()).unwrap();
        let export = ["export".into(), input, packed.clone(), "4".into()];
        execute(&export).unwrap();
        assert!(execute(&export).is_err());
        execute(&["verify".into(), packed.clone()]).unwrap();
        execute(&["unpack".into(), packed.clone(), output.clone()]).unwrap();
        NexusState::from_mnmf(&fs::read(output).unwrap()).unwrap();
        fs::write(&packed, [0; MAX_PACKED + 1]).unwrap();
        let rejected = path("rejected");
        assert!(execute(&["unpack".into(), packed, rejected.clone()]).is_err());
        assert!(!Path::new(&rejected).exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
