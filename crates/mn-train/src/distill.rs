//! One offline binary sequence. DATA lines: token bits, next-token mask bits,
//! optionally whitespace-separated signed teacher log-odds in hundredths.
//! v1 fixes SGD rate=1, zero initialization, T=2 and soft weight=0.5
//! (hard CE only without teacher logits). Checkpoints include the training data.
use mn_core::{
    engine::{self, Arg},
    frontend::project::Sources,
    model_format::{read_model, write_model, Model, TensorRecord},
};
use std::{fs::File, io::Read};

const USAGE: &str = "distill train DATA STEPS OUT | distill resume DATA IN STEPS OUT | distill eval DATA IN (1..64 total steps; DATA: 2..17 bits, mask, optional teacher centilogits on separate lines)";
const ARCH: &str = "mn-distill/bigram/v1";
const MAX_STEPS: u32 = 64;

fn read(path: &str, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() as u64 > limit {
        return Err(format!("{path}: exceeds {limit} bytes"));
    }
    Ok(bytes)
}

struct Batch {
    tokens: Vec<i32>,
    mask: Vec<i32>,
    teacher: Option<Vec<i32>>,
}

impl Batch {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut lines = std::str::from_utf8(bytes)
            .map_err(|_| "invalid DATA UTF-8")?
            .lines();
        let bits = |line: Option<&str>| -> Result<Vec<i32>, String> {
            line.ok_or(USAGE)?
                .bytes()
                .map(|b| match b {
                    b'0' => Ok(0),
                    b'1' => Ok(1),
                    _ => Err("expected binary digits".into()),
                })
                .collect()
        };
        let tokens = bits(lines.next())?;
        let mask = bits(lines.next())?;
        if !(2..=17).contains(&tokens.len()) || mask.len() + 1 != tokens.len() || !mask.contains(&1)
        {
            return Err(
                "expected 2..17 tokens and one mask bit per transition, at least one active".into(),
            );
        }
        let teacher = if let Some(line) = lines.next() {
            let q = line
                .split_ascii_whitespace()
                .map(|s| {
                    s.parse::<i32>()
                        .ok()
                        .filter(|n| (-100_000..=100_000).contains(n))
                        .ok_or("invalid teacher centilogit")
                })
                .collect::<Result<Vec<_>, _>>()?;
            if q.len() != mask.len() || lines.next().is_some() {
                return Err("teacher alignment mismatch".into());
            }
            Some(q)
        } else {
            None
        };
        Ok(Self {
            tokens,
            mask,
            teacher,
        })
    }

    fn source(&self) -> String {
        // Only parsed, bounded integers enter the generated Mongolia wrapper.
        let (train, loss) = if let Some(q) = &self.teacher {
            let args = format!("x,c::vector({q:?}),m,0.01,2.0,0.5");
            (
                format!("d::train({args},row,w,1.0,1)"),
                format!("d::loss({args},a,b)"),
            )
        } else {
            (
                "d::train_sequence(x,m,row,w,1.0,1)".into(),
                "d::sequence_loss(x,m,a,b)".into(),
            )
        };
        let data = format!(
            "let x=c::vector({:?}); let m=c::vector({:?});",
            self.tokens, self.mask
        );
        format!(
            "import std::ai::distill as d; import std::collections as c;
            fn update(row:i64,w:f64){{{data} print({train});}}
            fn score(a:f64,b:f64){{{data} print({loss});}}
            fn main(){{}}"
        )
    }

    fn encode(&self, step: u32, weights: [f64; 2]) -> Result<Vec<u8>, String> {
        let record = |name: &str, data: Vec<f64>| TensorRecord {
            name: name.into(),
            shape: vec![data.len() as u64],
            data,
        };
        let values = |v: &[i32]| v.iter().copied().map(f64::from).collect();
        let mut tensors = vec![
            record("step", vec![step.into()]),
            record("student", weights.to_vec()),
            record("tokens", values(&self.tokens)),
            record("mask", values(&self.mask)),
        ];
        if let Some(q) = &self.teacher {
            tensors.push(record("teacher", values(q)));
        }
        write_model(&Model {
            architecture: ARCH.into(),
            tensors,
        })
        .map_err(|e| e.to_string())
    }
}

fn checkpoint_step(bytes: &[u8]) -> Result<u32, String> {
    let model = read_model(bytes, &[ARCH]).map_err(|e| e.to_string())?;
    let step = model
        .tensor("step")
        .filter(|t| t.shape == [1])
        .and_then(|t| t.data.first())
        .copied()
        .filter(|s| s.fract() == 0.0 && (1.0..=f64::from(MAX_STEPS)).contains(s))
        .ok_or("invalid distill step")?;
    Ok(step as u32)
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let fields = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (data, input, count, out) = match *fields.as_slice() {
        ["train", d, n, o] => (d, None, Some(n), Some(o)),
        ["resume", d, i, n, o] => (d, Some(i), Some(n), Some(o)),
        ["eval", d, i] => (d, Some(i), None, None),
        ["--help"] => return Ok(USAGE.into()),
        _ => return Err(USAGE.into()),
    };
    let steps = match count {
        Some(n) => n
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=MAX_STEPS).contains(n))
            .ok_or(USAGE)?,
        None => 0,
    };
    let batch = Batch::parse(&read(data, 1024)?)?;
    let checkpoint = input.map(|p| read(p, 4096)).transpose()?;
    let start = checkpoint
        .as_deref()
        .map(checkpoint_step)
        .transpose()?
        .unwrap_or(0);
    let end = start + steps;
    if end > MAX_STEPS {
        return Err("distill exceeds 64 total steps".into());
    }
    let program = Sources::default()
        .parse(batch.source(), |p| Err(format!("unexpected import {p}")))
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let graph = engine::validate(&program).map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let call = |name: &str, args: &[Arg]| -> Result<f64, String> {
        graph
            .call(name, args)
            .map_err(|e| format!("{}: {}", e.code, e.detail))?
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid distill {name} result"))
    };
    let score = |[a, b]: [f64; 2]| {
        let loss = call("score", &[Arg::F64(a), Arg::F64(b)])?;
        if loss < 0.0 {
            return Err("invalid distillation batch".to_owned());
        }
        Ok(loss)
    };
    let mut w = [0.0; 2];
    let mut advance = |n: u32| -> Result<[f64; 2], String> {
        for _ in 0..n {
            for (row, v) in w.iter_mut().enumerate() {
                *v = call("update", &[Arg::I64(row as i64), Arg::F64(*v)])?;
            }
        }
        Ok(w)
    };
    let restored = advance(start)?;
    // Only the bounded step count is consumed before checking the entire
    // canonical record, including exact data, mode, shapes and student bits.
    if let Some(bytes) = checkpoint {
        if batch.encode(start, restored)? != bytes {
            return Err("distill checkpoint replay mismatch".into());
        }
    }
    let initial = score(restored)?;
    let weights = advance(steps)?;
    let loss = score(weights)?;
    if let Some(path) = out {
        let bytes = batch.encode(end, weights)?;
        crate::save_checkpoint(std::path::Path::new(path), &bytes, false)?;
    }
    let mode = if batch.teacher.is_some() {
        "soft"
    } else {
        "sequence"
    };
    Ok(format!(
        "mode={mode} step={end} initial_loss={initial} loss={loss} student={},{}",
        weights[0], weights[1]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn run(args: &[&str]) -> Result<String, String> {
        execute(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn replay_resume_and_eval() {
        let dir = std::env::temp_dir().join(format!("mn-distill-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let paths = ["data", "first", "resumed", "full", "bad"]
            .map(|s| dir.join(s).to_str().unwrap().to_owned());
        let [data, first, resumed, full, bad] = paths.each_ref().map(String::as_str);
        for teacher in ["", "-400 400 -400 400\n"] {
            fs::write(data, format!("00101\n0111\n{teacher}")).unwrap();
            let result = run(&["train", data, "2", first]).unwrap();
            let metric = |key: &str| {
                result
                    .split_whitespace()
                    .find_map(|s| s.strip_prefix(key))
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            };
            assert!(metric("loss=") < metric("initial_loss="));
            assert!(run(&["train", data, "1", first]).is_err());
            run(&["resume", data, first, "2", resumed]).unwrap();
            run(&["train", data, "4", full]).unwrap();
            assert_eq!(fs::read(full).unwrap(), fs::read(resumed).unwrap());
            assert!(run(&["eval", data, resumed]).unwrap().contains("step=4"));
            assert!(run(&["resume", data, first, "63", bad]).is_err());
            let mut model = read_model(&fs::read(full).unwrap(), &[ARCH]).unwrap();
            model
                .tensors
                .iter_mut()
                .find(|t| t.name == "student")
                .unwrap()
                .data[0] += 0.25;
            fs::write(bad, write_model(&model).unwrap()).unwrap();
            assert!(run(&["eval", data, bad]).unwrap_err().contains("replay"));
            fs::write(data, format!("10101\n0111\n{teacher}")).unwrap();
            assert!(run(&["eval", data, first]).unwrap_err().contains("replay"));
            for p in [first, resumed, full] {
                fs::remove_file(p).unwrap();
            }
        }
        fs::write(data, "01\n1\n").unwrap();
        fs::write(bad, [0; 4097]).unwrap();
        assert!(run(&["eval", data, bad]).unwrap_err().contains("4096"));
        fs::write(data, [0; 1025]).unwrap();
        assert!(run(&["train", data, "1", first])
            .unwrap_err()
            .contains("1024"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_invalid_data_and_steps() {
        for s in [
            "",
            "0\n1",
            "01\n0",
            "02\n1",
            "01\n11",
            "01\n1\n1 2",
            "01\n1\n100001",
            "01\n1\n0\nextra",
            "01\n1\nNaN",
            "010101010101010101\n11111111111111111",
        ] {
            assert!(Batch::parse(s.as_bytes()).is_err(), "{s:?}");
        }
        for n in ["0", "65", "-1", "1.5"] {
            assert_eq!(run(&["train", "unused", n, "unused"]).unwrap_err(), USAGE);
        }
    }

    #[test]
    fn min_and_max_sequence() {
        let path = std::env::temp_dir().join(format!("mn-distill-bounds-{}", std::process::id()));
        let data = path.to_str().unwrap();
        let out = format!("{data}.mnmf");
        for text in [
            "01\n1\n100",
            "01010101010101010\n1111111111111111\n1 -1 1 -1 1 -1 1 -1 1 -1 1 -1 1 -1 1 -1",
        ] {
            File::options()
                .create_new(true)
                .write(true)
                .open(data)
                .unwrap()
                .write_all(text.as_bytes())
                .unwrap();
            run(&["train", data, "1", &out]).unwrap();
            fs::remove_file(data).unwrap();
            fs::remove_file(&out).unwrap();
        }
    }
}
