//! Bounded multi-document BitLinear trigram. MNMF stores masters, exact training
//! corpus checksum, config, and document cursor for canonical replay; inference
//! repacks once per evaluation pass.
use mn_core::{
    engine::{self, Arg},
    frontend::project::Sources,
    model_format::{read_model, write_model, Model, TensorRecord},
    simd,
};
use std::{fs::File, io::Read, path::Path};

use crate::dataset::ByteDataset;

const V: usize = 264;
const D: usize = 16;
const LIMIT: u32 = 64;
const ARCH: &str = "mn-bitlm/trigram/v1";
const USAGE: &str = "bitlm train DATA STEPS OUT [--rate R] | resume DATA IN STEPS OUT [--rate R] | eval DATA IN (3..18 raw bytes, 1..64 cumulative steps)";
const ROOT: &str = "import std::ai::bitlm as b;
fn forward(w:Tensor<f64,[264,16]>,x:Tensor<f64,[16,16]>){print(b::logits(w,x));}
fn step(w:Tensor<f64,[264,16]>,g:Tensor<f64,[264,16]>,x:Tensor<f64,[16,16]>){print(b::update(w,g,x));}
fn main(){}";

#[derive(Debug, Clone, Copy)]
struct Config {
    rate: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self { rate: 1.0 }
    }
}

fn read(path: &str, max: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(max + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() as u64 > max {
        return Err(format!("{path}: exceeds {max} bytes"));
    }
    Ok(bytes)
}

struct Batch {
    x: Vec<f64>,
    targets: Vec<u8>,
}
impl Batch {
    fn new(data: &[u8]) -> Result<Self, String> {
        if !(3..=D + 2).contains(&data.len()) {
            return Err(USAGE.into());
        }
        let mut x = vec![0.; D * D];
        for (row, pair) in x
            .as_chunks_mut::<D>()
            .0
            .iter_mut()
            .zip(data.windows(2).take(data.len() - 2))
        {
            for (i, a) in row.iter_mut().enumerate() {
                *a = if pair[i / 8] & (1 << (i % 8)) == 0 {
                    -1.
                } else {
                    1.
                };
            }
        }
        Ok(Self {
            x,
            targets: data[2..].to_vec(),
        })
    }
    fn tensor(&self) -> Arg {
        tensor(D, self.x.clone())
    }
}
fn tensor(rows: usize, data: Vec<f64>) -> Arg {
    Arg::TensorF64 {
        rows,
        cols: D,
        data,
    }
}
fn call(graph: &engine::CheckedProgram<'_>, name: &str, args: &[Arg]) -> Result<Vec<f64>, String> {
    let text = graph
        .call(name, args)
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let values = text
        .split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | ','))
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or("invalid BitLM tensor")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != V * D {
        return Err("wrong BitLM tensor shape".into());
    }
    Ok(values)
}

struct Packed {
    codes: Vec<u8>,
    scales: Vec<f32>,
}
impl Packed {
    fn new(master: &[f64]) -> Result<Self, String> {
        let w = master.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let (codes, scales) = simd::quantize_ternary_packed(&w, V, D).map_err(|e| e.to_string())?;
        Ok(Self { codes, scales })
    }
    fn dense(&self) -> Result<Arg, String> {
        let codes = simd::unpack_ternary(&self.codes, V * D).map_err(|e| e.to_string())?;
        Ok(tensor(
            V,
            codes
                .iter()
                .enumerate()
                .map(|(i, &c)| f64::from(c) * f64::from(self.scales[i / D]))
                .collect(),
        ))
    }
    fn infer(&self, b: &Batch) -> Result<Vec<f64>, String> {
        let mut out = vec![0.; V * D];
        for (t, row) in
            b.x.as_chunks::<D>()
                .0
                .iter()
                .take(b.targets.len())
                .enumerate()
        {
            let x = row.iter().map(|&a| a as f32).collect::<Vec<_>>();
            let logits = simd::matvec_ternary(&self.codes, &self.scales, V, D, &x)
                .map_err(|e| e.to_string())?;
            for (k, z) in logits.into_iter().enumerate() {
                out[k * D + t] = z.into();
            }
        }
        Ok(out)
    }
}

// Stable 264-way CE. Replace active columns with mean logit derivatives.
fn objective(z: &mut [f64], b: &Batch) -> f64 {
    let n = b.targets.len() as f64;
    let mut loss = 0.;
    for (t, &y) in b.targets.iter().enumerate() {
        let target = usize::from(y) * D + t;
        let peak = z[t..]
            .iter()
            .step_by(D)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        loss += peak - z[target];
        let mut sum = 0.;
        for v in z[t..].iter_mut().step_by(D) {
            *v = (*v - peak).exp();
            sum += *v;
        }
        loss += sum.ln();
        for v in z[t..].iter_mut().step_by(D) {
            *v /= sum * n;
        }
        z[target] -= 1. / n;
    }
    loss / n
}

struct TrainingState {
    w: Vec<f64>,
    step: u32,
    data_cursor: usize,
    data_offset: usize,
    corpus_checksum: u32,
    config: Config,
}

impl TrainingState {
    fn new(corpus_checksum: u32, config: Config) -> Self {
        Self {
            w: vec![0.; V * D],
            step: 0,
            data_cursor: 0,
            data_offset: 0,
            corpus_checksum,
            config,
        }
    }

    fn to_mnmf(&self, data: &[Vec<u8>]) -> Result<Vec<u8>, String> {
        // Flatten documents for tokens tensor (for replay verification)
        let tokens: Vec<f64> = data
            .iter()
            .flat_map(|d| d.iter().copied().map(f64::from))
            .collect();
        write_model(&Model {
            architecture: ARCH.into(),
            tensors: vec![
                TensorRecord {
                    name: "step".into(),
                    shape: vec![],
                    data: vec![self.step as f64],
                },
                TensorRecord {
                    name: "data/cursor".into(),
                    shape: vec![],
                    data: vec![self.data_cursor as f64],
                },
                TensorRecord {
                    name: "data/offset".into(),
                    shape: vec![],
                    data: vec![self.data_offset as f64],
                },
                TensorRecord {
                    name: "corpus/checksum".into(),
                    shape: vec![],
                    data: vec![self.corpus_checksum as f64],
                },
                TensorRecord {
                    name: "config/rate".into(),
                    shape: vec![],
                    data: vec![self.config.rate],
                },
                TensorRecord {
                    name: "tokens".into(),
                    shape: vec![tokens.len() as u64],
                    data: tokens,
                },
                TensorRecord {
                    name: "master".into(),
                    shape: vec![V as u64, D as u64],
                    data: self.w.clone(),
                },
            ],
        })
        .map_err(|e| e.to_string())
    }

    fn from_mnmf(bytes: &[u8]) -> Result<Self, String> {
        let model = read_model(bytes, &[ARCH]).map_err(|e| e.to_string())?;

        let get_scalar = |name: &str| -> Result<f64, String> {
            let t = model
                .tensor(name)
                .ok_or_else(|| format!("MNMF missing tensor {name}"))?;
            if !t.shape.is_empty() || t.data.len() != 1 || !t.data[0].is_finite() {
                return Err(format!("MNMF tensor {name} is not a finite scalar"));
            }
            if t.data[0] < 0.0 || t.data[0].fract() != 0.0 {
                return Err(format!("invalid checkpoint counter {name}"));
            }
            Ok(t.data[0])
        };

        let step = get_scalar("step")? as u32;
        let data_cursor = get_scalar("data/cursor")? as usize;
        let data_offset = get_scalar("data/offset")? as usize;
        let corpus_checksum = get_scalar("corpus/checksum")? as u32;
        let config_rate = model
            .tensor("config/rate")
            .and_then(|t| {
                if t.shape.is_empty()
                    && t.data.len() == 1
                    && t.data[0].is_finite()
                    && t.data[0] > 0.0
                {
                    Some(t.data[0])
                } else {
                    None
                }
            })
            .unwrap_or(1.0);

        let master = model
            .tensor("master")
            .ok_or("missing BitLM master")?
            .data
            .clone();
        if master.len() != V * D {
            return Err("BitLM master shape mismatch".into());
        }

        Ok(Self {
            w: master,
            step,
            data_cursor,
            data_offset,
            corpus_checksum,
            config: Config { rate: config_rate },
        })
    }

    /// Enforce that this checkpoint is bound to the given corpus checksum and
    /// training rate. Applied on resume only; evaluation may use held-out data.
    fn check_binding(&self, expected_checksum: u32, expected_rate: f64) -> Result<(), String> {
        if self.corpus_checksum != expected_checksum {
            return Err("BitLM resume corpus checksum mismatch".into());
        }
        if (self.config.rate - expected_rate).abs() > f64::EPSILON {
            return Err("BitLM resume config rate mismatch".into());
        }
        Ok(())
    }
}

fn advance(
    graph: &engine::CheckedProgram<'_>,
    documents: &[Vec<u8>],
    state: &mut TrainingState,
    steps: u32,
) -> Result<(), String> {
    for _ in 0..steps {
        let b = make_batch_from_documents(documents, state.data_cursor, state.data_offset)?;
        let mut g = call(
            graph,
            "forward",
            &[Packed::new(&state.w)?.dense()?, b.tensor()],
        )?;
        objective(&mut g, &b);
        // Apply learning rate
        for val in &mut g {
            *val *= state.config.rate;
        }
        state.w = call(
            graph,
            "step",
            &[tensor(V, state.w.clone()), tensor(V, g), b.tensor()],
        )?;
        // Advance to the next window, isolating documents (never crossing a
        // document boundary) and wrapping across the corpus.
        let (c, o) = next_position(documents, state.data_cursor, state.data_offset);
        state.data_cursor = c;
        state.data_offset = o;
    }
    Ok(())
}

/// First valid training window (document with at least 3 bytes).
fn first_position(documents: &[Vec<u8>]) -> Result<(usize, usize), String> {
    documents
        .iter()
        .position(|d| d.len() >= 3)
        .map(|i| (i, 0))
        .ok_or_else(|| "no document with at least 3 bytes".into())
}

/// Next valid window after `(cursor, offset)`, advancing one byte within the
/// current document, else the start of the next document with >= 3 bytes.
/// Windows never span two documents. Stays put when no valid window exists.
fn next_position(documents: &[Vec<u8>], cursor: usize, offset: usize) -> (usize, usize) {
    let n = documents.len();
    if n == 0 {
        return (cursor, offset);
    }
    let start = cursor % n;
    // Try the next byte in the current document first.
    let mut c = start;
    let mut o = offset + 1;
    for _ in 0..=n {
        let len = documents[c].len();
        if len >= 3 && o + 3 <= len {
            return (c, o);
        }
        c = (c + 1) % n;
        o = 0;
    }
    (start, offset)
}

fn make_batch_from_documents(
    documents: &[Vec<u8>],
    cursor: usize,
    offset: usize,
) -> Result<Batch, String> {
    // For trigram, we need 3..=18 bytes from the current document position
    if cursor >= documents.len() {
        return Err("data cursor out of bounds".into());
    }
    let doc = &documents[cursor];
    if offset + 3 > doc.len() {
        return Err("data offset out of bounds".into());
    }
    let end = (offset + D + 2).min(doc.len());
    let data = &doc[offset..end];
    Batch::new(data)
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let fields = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (cmd, rest) = match fields.split_first() {
        Some((c, r)) => (c, r),
        None => return Err(USAGE.into()),
    };

    // Parse positional args and flags (flags at the end like nexus)
    let (path, input, count, out, flags) = match *cmd {
        "train" => {
            let [d, n, o, f @ ..] = rest else {
                return Err(USAGE.into());
            };
            (*d, None, Some(*n), Some(*o), f)
        }
        "resume" => {
            let [d, i, n, o, f @ ..] = rest else {
                return Err(USAGE.into());
            };
            (*d, Some(*i), Some(*n), Some(*o), f)
        }
        "eval" => {
            let [d, i, f @ ..] = rest else {
                return Err(USAGE.into());
            };
            (*d, Some(*i), None, None, f)
        }
        "--help" => return Ok(USAGE.into()),
        _ => return Err(USAGE.into()),
    };

    // Parse flags
    let mut config = Config::default();
    let allowed = ["--rate"];
    let mut i = 0;
    while i < flags.len() {
        let key = flags[i];
        if !allowed.contains(&key) {
            return Err(USAGE.into());
        }
        i += 1;
        if i >= flags.len() {
            return Err(USAGE.into());
        }
        let val = flags[i];
        match key {
            "--rate" => {
                config.rate = val
                    .parse::<f64>()
                    .ok()
                    .filter(|r| *r > 0.0 && *r <= 1.0)
                    .ok_or(USAGE)?;
            }
            _ => return Err(USAGE.into()),
        }
        i += 1;
    }

    let steps = match count {
        Some(n) => n
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=LIMIT).contains(n))
            .ok_or(USAGE)?,
        None => 0,
    };

    // Load dataset (multi-document support)
    let dataset = ByteDataset::load(Path::new(path), Some(b'\n'))
        .map_err(|e| format!("dataset load: {e}"))?;
    let documents = dataset.documents;
    let corpus_checksum = dataset.checksum;

    if documents.is_empty() {
        return Err("no documents in dataset".into());
    }

    let mut sources = Sources::default();
    let program = sources
        .parse(ROOT.into(), |_| Err("unexpected import".into()))
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let graph = engine::validate(&program).map_err(|e| format!("{}: {}", e.code, e.detail))?;

    let mut state = TrainingState::new(corpus_checksum, config);
    let (first_c, first_o) = first_position(&documents)?;
    state.data_cursor = first_c;
    state.data_offset = first_o;
    let mut start = 0u32;

    if let Some(path) = input {
        let bytes = read(path, 40000)?;
        let loaded_state = TrainingState::from_mnmf(&bytes)?;

        start = loaded_state.step;

        if start + steps > LIMIT {
            return Err(USAGE.into());
        }

        // Resume enforces corpus/config binding; eval on held-out data may use a
        // different corpus and skips replay verification in that case.
        let bound = loaded_state
            .check_binding(corpus_checksum, config.rate)
            .is_ok();
        if *cmd == "resume" {
            loaded_state.check_binding(corpus_checksum, config.rate)?;
        }
        if bound {
            // Replay to verify checkpoint: start from zeros at the first window
            // and train for `start` steps, reproducing weights and position.
            let mut replay_state = TrainingState::new(corpus_checksum, loaded_state.config);
            replay_state.data_cursor = first_c;
            replay_state.data_offset = first_o;
            advance(&graph, &documents, &mut replay_state, start)?;
            replay_state.step = start;
            if replay_state.to_mnmf(&documents)? != bytes {
                return Err("BitLM checkpoint replay mismatch".into());
            }
        }

        // Use loaded state for continued training / evaluation
        state = loaded_state;
    }

    let score = |w: &[f64], cursor: usize, offset: usize| -> Result<f64, String> {
        let b = make_batch_from_documents(&documents, cursor, offset)?;
        Ok(objective(&mut Packed::new(w)?.infer(&b)?, &b))
    };

    let start_pos = (state.data_cursor, state.data_offset);
    let before = score(&state.w, start_pos.0, start_pos.1)?;
    advance(&graph, &documents, &mut state, steps)?;
    let loss = score(&state.w, start_pos.0, start_pos.1)?;

    state.step = start + steps;

    if let Some(path) = out {
        crate::save_checkpoint(Path::new(path), &state.to_mnmf(&documents)?, false)?;
    }
    Ok(format!(
        "bitlm {} classes={V} steps={} packed_bytes={} initial_loss={before:.9} loss={loss:.9}",
        cmd,
        state.step,
        V * D / 4 + V * 4
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn causal_packed_projection() -> Result<(), String> {
        assert!(Batch::new(&[0; 2]).is_err());
        assert!(Batch::new(&[0; 19]).is_err());
        let b = Batch::new(&[0, 255, 0, 255, 0])?;
        let other = Batch::new(&[0, 255, 255, 0, 0])?;
        let w = (0..V * D)
            .map(|i| ((i % 7) as f64 - 3.) / 8.)
            .collect::<Vec<_>>();
        let p = Packed::new(&w)?;
        let z = p.infer(&b)?;
        let changed = p.infer(&other)?;
        let codes = simd::unpack_ternary(&p.codes, V * D).map_err(|e| e.to_string())?;
        for k in 0..V {
            assert_eq!(z[k * D], changed[k * D]);
            let dot = (0..D)
                .map(|j| f64::from(codes[k * D + j]) * b.x[j])
                .sum::<f64>();
            assert_eq!(z[k * D], dot * f64::from(p.scales[k]));
        }
        assert_ne!(z[1], changed[1]);
        let mut uniform = vec![0.; V * D];
        assert!((objective(&mut uniform, &b) - (V as f64).ln()).abs() < 1e-12);
        assert!(uniform[0] < 0. && uniform[255 * D + 1] < 0. && uniform[263 * D] > 0.);
        Ok(())
    }

    #[test]
    fn loss_replay_and_tamper() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("mn-bitlm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let paths = ["data", "one", "two", "split", "bad"]
            .map(|s| dir.join(s).to_string_lossy().into_owned());
        let [data, one, two, split, bad] = &paths;
        // Write single document (no newlines)
        fs::write(data, "00110011001100110011")?;
        let run = |a: &[&str]| execute(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        run(&["train", data, "1", one])?;
        let report = run(&["train", data, "2", two])?;
        let loss = report
            .split_whitespace()
            .last()
            .ok_or("missing loss")?
            .trim_start_matches("loss=")
            .parse::<f64>()?;
        assert!(loss < 1., "{report}");
        run(&["resume", data, one, "1", split])?;
        assert_eq!(fs::read(split)?, fs::read(two)?);
        // Tamper with checkpoint
        let bytes = fs::read(one)?;
        let model = read_model(&bytes, &[ARCH]).map_err(|e| e.to_string())?;
        let mut tampered = model.clone();
        // Corrupt master weights
        if let Some(t) = tampered.tensors.iter_mut().find(|t| t.name == "master") {
            t.data[0] = 999.0;
        }
        fs::write(bad, write_model(&tampered).map_err(|e| e.to_string())?)?;
        assert!(run(&["eval", data, bad]).unwrap_err().contains("replay"));
        // Change data
        fs::write(data, b"heldout")?;
        run(&["eval", data, two])?;
        assert!(run(&["resume", data, one, "1", bad])
            .unwrap_err()
            .contains("mismatch"));
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn multi_document_training() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("mn-bitlm-md-{}", std::process::id()));
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let data = dir.join("data").to_string_lossy().into_owned();
        let out = dir.join("out").to_string_lossy().into_owned();
        let resume_out = dir.join("resume_out").to_string_lossy().into_owned();

        // Two documents
        fs::write(&data, "0011001100\n1100110011\n").map_err(|e| e.to_string())?;

        let run = |a: &[&str]| execute(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());

        // Train on both documents
        run(&["train", &data, "2", &out])?;

        // Resume should work with same data
        run(&["resume", &data, &out, "1", &resume_out])?;

        // Different data should fail
        fs::write(&data, "different\n").map_err(|e| e.to_string())?;
        assert!(run(&["resume", &data, &out, "1", &resume_out]).is_err());

        fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
        Ok(())
    }

    #[test]
    fn documents_are_isolated_and_visited() {
        // Windows never cross a document boundary.
        let docs = vec![b"0011001100".to_vec(), b"1110001110".to_vec()];
        // Every batch taken at any reachable position must be a sub-slice of a
        // single document.
        let mut c = 0usize;
        let mut o = 0usize;
        for _ in 0..40 {
            let b = make_batch_from_documents(&docs, c, o).expect("valid window");
            let window_len = b.targets.len() + 2;
            assert!(
                window_len <= docs[c].len(),
                "window crossed document boundary"
            );
            assert!(o + window_len <= docs[c].len(), "window exceeded document");
            let (nc, no) = next_position(&docs, c, o);
            (c, o) = (nc, no);
        }
        // A corpus of short (<3 byte) documents has no valid window.
        let short = vec![b"ab".to_vec(), b"cd".to_vec()];
        assert!(first_position(&short).is_err());
        // first_position skips short documents and returns the first usable one.
        let mixed = vec![b"a".to_vec(), b"xyz".to_vec()];
        assert_eq!(first_position(&mixed).unwrap(), (1, 0));
    }

    #[test]
    fn training_advances_through_all_documents() {
        // Two documents; after enough steps the cursor must have moved past the
        // first document, proving all documents are visited (isolated, in order).
        let docs = vec![b"0011001100".to_vec(), b"1100110011".to_vec()];
        let mut seen = std::collections::HashSet::new();
        let (mut c, mut o) = first_position(&docs).unwrap();
        for _ in 0..30 {
            seen.insert(c);
            let (nc, no) = next_position(&docs, c, o);
            (c, o) = (nc, no);
        }
        assert!(
            seen.contains(&0) && seen.contains(&1),
            "both documents visited"
        );
    }

    #[test]
    fn config_binding() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("mn-bitlm-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let data = dir.join("data").to_string_lossy().into_owned();
        let out = dir.join("out").to_string_lossy().into_owned();
        let out2 = dir.join("out2").to_string_lossy().into_owned();

        fs::write(&data, "0011001100\n").map_err(|e| e.to_string())?;

        let run = |a: &[&str]| execute(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());

        // Train with rate 0.5
        run(&["train", &data, "1", &out, "--rate", "0.5"])?;

        // Resume with different rate should fail
        assert!(run(&["resume", &data, &out, "1", &out2, "--rate", "0.1"]).is_err());

        // Resume with same rate should work
        run(&["resume", &data, &out, "1", &out2, "--rate", "0.5"])?;

        fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
        Ok(())
    }
}
