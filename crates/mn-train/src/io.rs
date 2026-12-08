//! Bounded CSV data and versioned, exclusively published training checkpoints.
use crate::optim::{Algorithm, State};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_ROWS: usize = 1024;
const MAX_CSV: usize = 131_072;
const FRAME_BYTES: usize = 214;
const MODEL: [u8; 8] = [1, 1, 1, 2, 1, 2, 7, 1];
static SERIAL: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub(crate) struct Dataset {
    pub rows: Vec<(f64, f64)>,
}

fn bounded_read(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() > max as u64 {
        return Err("expected a regular file within the size limit".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(max as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() > max {
        return Err("input exceeds the size limit".into());
    }
    Ok(bytes)
}

fn dimensions(rows: usize, batch: usize) -> Result<(), String> {
    if !(1..=MAX_ROWS).contains(&rows) || !(1..=8).contains(&batch) {
        return Err("expected 1–1024 rows and a batch size of 1–8".into());
    }
    Ok(())
}

impl Dataset {
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let input = bounded_read(path, MAX_CSV)?;
        let text = std::str::from_utf8(&input).map_err(|_| "data must be UTF-8")?;
        let mut rows = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if i == MAX_ROWS {
                return Err("data exceeds 1024 rows".into());
            }
            let invalid = || format!("data row {} requires two finite decimal values", i + 1);
            let (x, y) = line.split_once(',').ok_or_else(invalid)?;
            let parse = |s: &str| {
                s.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(invalid)
            };
            rows.push((parse(x)?, parse(y)?));
        }
        dimensions(rows.len(), 1)?;
        Ok(Self { rows })
    }

    pub(crate) fn batch(&self, step: u64, batch_size: usize) -> Result<Vec<(f64, f64)>, String> {
        dimensions(self.rows.len(), batch_size)?;
        let chunks = self.rows.len().div_ceil(batch_size);
        let start = (step % chunks as u64) as usize * batch_size;
        Ok(self.rows[start..self.rows.len().min(start + batch_size)].to_vec())
    }
}

fn crc32(input: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in input {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn encode(state: &State, data: &Dataset, batch_size: usize) -> Result<Vec<u8>, String> {
    dimensions(data.rows.len(), batch_size)?;
    state.validate()?;
    let mut bytes = Vec::with_capacity(FRAME_BYTES + 16 * data.rows.len());
    bytes.extend(b"MNTR");
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(MODEL);
    bytes.push(match state.algorithm {
        Algorithm::Sgd => 1,
        Algorithm::Adam => 2,
        Algorithm::AdamW => 3,
    });
    bytes.push(batch_size as u8);
    bytes.extend((data.rows.len() as u16).to_le_bytes());
    bytes.extend(state.step.to_le_bytes());
    bytes.extend(state.seed.to_le_bytes());
    bytes.extend(state.rate.to_le_bytes());
    for value in state.weights.iter().chain(&state.m).chain(&state.v) {
        bytes.extend(value.to_le_bytes());
    }
    for (x, y) in &data.rows {
        if !x.is_finite() || !y.is_finite() {
            return Err("non-finite training data".into());
        }
        bytes.extend(x.to_le_bytes());
        bytes.extend(y.to_le_bytes());
    }
    bytes.extend(crc32(&bytes).to_le_bytes());
    Ok(bytes)
}

pub(crate) fn save(
    path: &Path,
    state: &State,
    data: &Dataset,
    batch_size: usize,
) -> Result<(), String> {
    let bytes = encode(state, data, batch_size)?;
    let directory = path.parent().ok_or("invalid checkpoint path")?;
    for _ in 0..32 {
        let suffix = SERIAL.fetch_add(1, Ordering::Relaxed);
        let temp = directory.join(format!(".mntr-{}-{suffix}.tmp", std::process::id()));
        // Even a destination using our temporary naming scheme must publish atomically.
        if path.file_name() == temp.file_name() {
            continue;
        }
        let mut f = match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("creating checkpoint: {e}")),
        };
        let result = f.write_all(&bytes).and_then(|_| f.sync_all());
        drop(f);
        let result = result.and_then(|_| fs::hard_link(&temp, path));
        let _ = fs::remove_file(&temp);
        return result.map_err(|e| format!("saving checkpoint {}: {e}", path.display()));
    }
    Err("temporary checkpoint names unavailable".into())
}

fn take<const N: usize>(cursor: &mut &[u8]) -> Result<[u8; N], String> {
    let (value, rest) = cursor
        .split_first_chunk::<N>()
        .ok_or("truncated checkpoint")?;
    *cursor = rest;
    Ok(*value)
}

fn decode(bytes: &[u8]) -> Result<(State, Dataset, usize), String> {
    if !(FRAME_BYTES..=FRAME_BYTES + 16 * MAX_ROWS).contains(&bytes.len()) {
        return Err("invalid checkpoint length".into());
    }
    let (body, mut trailer) = bytes.split_at(bytes.len() - 4);
    if crc32(body) != u32::from_le_bytes(take(&mut trailer)?) {
        return Err("checkpoint checksum mismatch".into());
    }
    let mut cursor = body;
    if &take::<4>(&mut cursor)? != b"MNTR" || u16::from_le_bytes(take(&mut cursor)?) != 1 {
        return Err("unsupported checkpoint header or version".into());
    }
    if take::<8>(&mut cursor)? != MODEL {
        return Err("incompatible model, dtype or shape".into());
    }
    let algorithm = match take(&mut cursor)? {
        [1] => Algorithm::Sgd,
        [2] => Algorithm::Adam,
        [3] => Algorithm::AdamW,
        _ => return Err("unknown checkpoint optimizer".into()),
    };
    let batch_size = take::<1>(&mut cursor)?[0] as usize;
    let n = usize::from(u16::from_le_bytes(take(&mut cursor)?));
    dimensions(n, batch_size)?;
    if FRAME_BYTES + 16 * n != bytes.len() {
        return Err("checkpoint row count and length disagree".into());
    }
    let step = u64::from_le_bytes(take(&mut cursor)?);
    let seed = u64::from_le_bytes(take(&mut cursor)?);
    let rate = f64::from_le_bytes(take(&mut cursor)?);
    let mut vector = || -> Result<[f64; 7], String> {
        let mut values = [0.0; 7];
        for v in &mut values {
            *v = f64::from_le_bytes(take(&mut cursor)?);
        }
        Ok(values)
    };
    let state = State {
        algorithm,
        step,
        seed,
        rate,
        weights: vector()?,
        m: vector()?,
        v: vector()?,
    };
    state.validate()?;
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let x = f64::from_le_bytes(take(&mut cursor)?);
        let y = f64::from_le_bytes(take(&mut cursor)?);
        if !x.is_finite() || !y.is_finite() {
            return Err("non-finite checkpoint data".into());
        }
        rows.push((x, y));
    }
    Ok((state, Dataset { rows }, batch_size))
}

pub(crate) fn load(path: &Path) -> Result<(State, Dataset, usize), String> {
    decode(&bounded_read(path, FRAME_BYTES + 16 * MAX_ROWS)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            let id = SERIAL.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("mntr-test-{}-{id}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn data() -> Dataset {
        Dataset {
            rows: vec![(-0.0, 1.0), (1.0, 2.0), (4.0, -3.0)],
        }
    }
    #[test]
    fn batch_wrap_tail_and_bounds() {
        let data = data();
        assert_eq!(data.batch(0, 2).unwrap(), &data.rows[..2]);
        assert_eq!(data.batch(1, 2).unwrap(), &data.rows[2..]);
        assert_eq!(data.batch(u64::MAX, 2).unwrap(), &data.rows[2..]);
        assert_eq!(data.batch(u64::MAX, 8).unwrap(), data.rows);
        assert!(data.batch(0, 0).is_err());
        assert!(data.batch(0, 9).is_err());
        assert!(Dataset { rows: Vec::new() }.batch(0, 1).is_err());
    }
    #[test]
    fn bounded_csv_parser() {
        let dir = Temp::new();
        let path = dir.0.join("train.csv");
        fs::write(&path, b"-0, 1e-2\r\n+2.0 , -3\n").unwrap();
        let rows = Dataset::load(&path).unwrap().rows;
        assert_eq!(rows[0].0.to_bits(), (-0.0f64).to_bits());
        assert_eq!(rows[0].1, 0.01);
        assert_eq!(rows[1], (2.0, -3.0));
        for invalid in [
            &b""[..],
            b"1,2\n\n",
            b"1,2,3",
            b"1",
            b"x,y",
            b"NaN,1",
            b"2,1e999",
            &[0xff, b',', b'1'],
        ] {
            fs::write(&path, invalid).unwrap();
            assert!(Dataset::load(&path).is_err());
        }
        fs::write(&path, "1,2\n".repeat(MAX_ROWS + 1)).unwrap();
        assert!(Dataset::load(&path).is_err());
        fs::write(&path, vec![b' '; MAX_CSV + 1]).unwrap();
        assert!(Dataset::load(&path).is_err());
    }

    fn repaired_checksum(bytes: &mut [u8]) {
        let k = bytes.len() - 4;
        let c = crc32(&bytes[..k]);
        bytes[k..].copy_from_slice(&c.to_le_bytes());
    }

    #[test]
    fn wire_is_bounded_and_checked_before_use() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        let state = State::new(Algorithm::AdamW, 0.01, 13).unwrap();
        let bytes = encode(&state, &data(), 2).unwrap();
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n]).is_err());
        }
        for index in [0, 4, 6, 7, 12, 14, 15, 16] {
            let mut bad = bytes.clone();
            bad[index] = 0xff;
            repaired_checksum(&mut bad);
            assert!(decode(&bad).is_err(), "offset {index}");
        }
        let mut bad = bytes.clone();
        bad[42] ^= 1;
        assert!(decode(&bad).is_err());
        for i in [34, 42, 98, 154, 210, 218] {
            let mut bad = bytes.clone();
            bad[i..i + 8].copy_from_slice(&f64::NAN.to_le_bytes());
            repaired_checksum(&mut bad);
            assert!(decode(&bad).is_err());
        }
        let mut bad = bytes.clone();
        bad.push(0);
        repaired_checksum(&mut bad);
        assert!(decode(&bad).is_err());
        let mut invalid = data();
        invalid.rows[0].0 = f64::INFINITY;
        assert!(encode(&state, &invalid, 2).is_err());
    }

    #[test]
    fn round_trip_next_step_matches_and_save_never_replaces() {
        for algorithm in [Algorithm::Adam, Algorithm::AdamW, Algorithm::Sgd] {
            let dir = Temp::new();
            let path = dir.0.join("train.mntr");
            let mut state = State::new(algorithm, 0.01, 112).unwrap();
            let gradient = [-1.0, 0.25, 3.0, 2.0, -0.01, 2.25, -1.5];
            state.update(&gradient).unwrap();
            let data = data();
            save(&path, &state, &data, 2).unwrap();
            let original = fs::read(&path).unwrap();
            let (mut loaded, rows, b) = load(&path).unwrap();
            assert_eq!(rows.rows[0].0.to_bits(), (-0.0f64).to_bits());
            assert_eq!(encode(&loaded, &rows, b).unwrap(), original);
            loaded.update(&gradient).unwrap();
            state.update(&gradient).unwrap();
            assert_eq!(
                encode(&state, &data, b).unwrap(),
                encode(&loaded, &rows, b).unwrap()
            );
            assert!(save(&path, &loaded, &rows, b).is_err());
            assert_eq!(fs::read(&path).unwrap(), original);
            assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
        }
    }
}
