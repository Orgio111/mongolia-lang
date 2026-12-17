//! Bounded CPU demo. The base is a closed, versioned family, not an input file.
use mn_core::{
    engine,
    frontend::project::Sources,
    model_format::{read_model, write_model, Model, TensorRecord},
};
use std::{fs::File, io::Read};

const USAGE:&str="adapter train MODE BASE STEPS OUT | adapter eval MODE BASE IN | adapter resume MODE BASE IN STEPS OUT (MODE=lora|nf4 BASE=0..255 STEPS=1..1000)";
const NF4: [f64; 16] = [
    -1.,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.,
];

struct Packed {
    scale: f64,
    codes: [u8; 8],
}
impl Packed {
    fn pack(w: &[f64; 16]) -> Self {
        let scale = w.iter().map(|x| x.abs()).fold(0., f64::max);
        let mut codes = [0; 8];
        for (i, x) in w.iter().enumerate() {
            let mut best = 7;
            for (j, value) in NF4.iter().enumerate() {
                if (x - scale * value).abs() < (x - scale * NF4[best]).abs() {
                    best = j;
                }
            }
            codes[i / 2] |= (best as u8) << (4 * (i % 2));
        }
        Self { scale, codes }
    }
    fn unpack(&self) -> [f64; 16] {
        std::array::from_fn(|i| {
            self.scale * NF4[((self.codes[i / 2] >> (4 * (i % 2))) & 15) as usize]
        })
    }
}

// v1 identity is injective: diagonal = (256 + id)/256, also the NF4 absmax.
// Changing the recipe, codebook, target or optimizer requires a version bump.
fn base(id: u8) -> [f64; 16] {
    std::array::from_fn(|i| {
        if i % 5 == 0 {
            1. + f64::from(id) / 256.
        } else if i % 2 == (i / 4) % 2 {
            0.21
        } else {
            0.29
        }
    })
}

#[derive(Debug, PartialEq)]
struct State {
    a: [f64; 4],
    b: [f64; 4],
    step: u32,
}
impl State {
    fn new() -> Self {
        Self {
            a: [0.25, -0.25, 0.25, -0.25],
            b: [0.; 4],
            step: 0,
        }
    }
    fn encode(&self, arch: &str) -> Result<Vec<u8>, String> {
        let record = |name: &str, shape: Vec<u64>, data: Vec<f64>| TensorRecord {
            name: name.into(),
            shape,
            data,
        };
        write_model(&Model {
            architecture: arch.into(),
            tensors: vec![
                record("adapter/a", vec![4, 1], self.a.to_vec()),
                record("adapter/b", vec![1, 4], self.b.to_vec()),
                record("step", vec![1], vec![self.step.into()]),
            ],
        })
        .map_err(|e| e.to_string())
    }
    fn decode(bytes: &[u8], arch: &str) -> Result<Self, String> {
        let m = read_model(bytes, &[arch]).map_err(|e| e.to_string())?;
        let get = |name: &str, shape: &[u64]| {
            m.tensor(name)
                .filter(|t| t.shape == shape && t.data.iter().all(|v| v.is_finite()))
                .map(|t| t.data.as_slice())
                .ok_or_else(|| format!("invalid {name}"))
        };
        let step = get("step", &[1])?[0];
        if m.tensors.len() != 3 || step.fract() != 0. || !(0.0..=1000.).contains(&step) {
            return Err("invalid adapter checkpoint".into());
        }
        Ok(Self {
            a: get("adapter/a", &[4, 1])?.try_into().map_err(|_| "bad A")?,
            b: get("adapter/b", &[1, 4])?.try_into().map_err(|_| "bad B")?,
            step: step as u32,
        })
    }
}

fn evaluate(
    graph: &engine::CheckedProgram<'_>,
    w: &[f64; 16],
    s: &State,
) -> Result<[f64; 9], String> {
    let tensor = |rows, cols, data: &[f64]| engine::Arg::TensorF64 {
        rows,
        cols,
        data: data.to_vec(),
    };
    let output = graph
        .call(
            "evaluate",
            &[tensor(4, 4, w), tensor(4, 1, &s.a), tensor(1, 4, &s.b)],
        )
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let values = output
        .split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | ','))
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("invalid adapter output: {output}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    values
        .try_into()
        .map_err(|_| format!("unexpected adapter output: {output}"))
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let fields = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (mode, id, input, count, out) = match *fields.as_slice() {
        ["train", m, id, n, p] => (m, id, None, Some(n), Some(p)),
        ["eval", m, id, p] => (m, id, Some(p), None, None),
        ["resume", m, id, p, n, q] => (m, id, Some(p), Some(n), Some(q)),
        _ => return Err(USAGE.into()),
    };
    let id = id.parse::<u8>().map_err(|_| USAGE)?;
    let full = base(id);
    let w = match mode {
        "lora" => full,
        "nf4" => Packed::pack(&full).unpack(),
        _ => return Err(USAGE.into()),
    };
    let arch = format!("mn-adapter/v1/{mode}/{id}");
    let steps = match count {
        None => 0,
        Some(n) => n
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=1000).contains(n))
            .ok_or(USAGE)?,
    };
    let mut state = if let Some(path) = input {
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|f| f.take(4097).read_to_end(&mut bytes))
            .map_err(|e| e.to_string())?;
        if bytes.len() > 4096 {
            return Err("adapter checkpoint too large".into());
        }
        State::decode(&bytes, &arch)?
    } else {
        State::new()
    };
    if steps + state.step > 1000 {
        return Err("adapter exceeds 1000 total steps".into());
    }
    let body="import std::ai::adapter as adapter;
        fn evaluate(w: Tensor<f64,[4,4]>, a: Tensor<f64,[4,1]>, b: Tensor<f64,[1,4]>) { adapter::evaluate(w,a,b); }";
    let mut sources = Sources::default();
    let program = sources
        .parse(format!("{body}\nfn main(){{}}"), |_| {
            Err("unexpected import".into())
        })
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let graph = engine::validate(&program).map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let mut result = evaluate(&graph, &w, &state)?;
    let initial = result[0];
    for _ in 0..steps {
        for i in 0..4 {
            state.a[i] -= 0.2 * result[i + 1];
            state.b[i] -= 0.2 * result[i + 5];
        }
        state.step += 1;
        result = evaluate(&graph, &w, &state)?;
    }
    if let Some(path) = out {
        let bytes = state.encode(&arch)?;
        crate::save_checkpoint(std::path::Path::new(path), &bytes, false)?;
    }
    let mse = w
        .iter()
        .zip(full)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / 16.;
    Ok(format!(
        "mode={mode} base={id} step={} base_mse={mse} initial_loss={initial} loss={}",
        state.step, result[0]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packing() {
        let packed = Packed::pack(&NF4);
        assert_eq!(
            packed.codes,
            [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
        );
        assert_eq!(packed.unpack(), NF4);
        assert_eq!(Packed::pack(&[0.; 16]).codes, [0x77; 8]);
        let w = base(17);
        let p = Packed::pack(&w);
        assert_eq!(p.scale, 1. + 17. / 256.);
        assert_ne!(p.unpack(), w);
    }

    #[test]
    fn invalid_state() {
        let mut state = State::new();
        state.step = 1001;
        let bytes = state.encode("test").unwrap();
        assert!(State::decode(&bytes, "test").is_err());
        assert!(State::decode(&bytes[..20], "test").is_err());
        assert!(execute(&["train", "lora", "0", "0", "unused"].map(String::from)).is_err());
    }

    #[test]
    fn train_reload_resume() {
        let dir = std::env::temp_dir().join(format!("mn-adapter-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let run = |args: &[&str]| execute(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        for mode in ["lora", "nf4"] {
            let path = |suffix: &str| {
                dir.join(format!("{mode}-{suffix}"))
                    .to_str()
                    .unwrap()
                    .to_owned()
            };
            let first = path("first");
            let split = path("split");
            let full = path("full");
            run(&["train", mode, "0", "5", &first]).unwrap();
            let resumed = run(&["resume", mode, "0", &first, "15", &split]).unwrap();
            let report = run(&["train", mode, "0", "20", &full]).unwrap();
            println!("{report}");
            let eval = run(&["eval", mode, "0", &split]).unwrap();
            let metric = |text: &str, key: &str| {
                text.split_whitespace()
                    .find_map(|s| s.strip_prefix(key))
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            };
            let loss = metric(&report, "loss=");
            assert!(loss < metric(&report, "initial_loss=") * 0.25);
            assert_eq!(loss, metric(&resumed, "loss="));
            assert_eq!(loss, metric(&eval, "loss="));
            let bytes = std::fs::read(&full).unwrap();
            assert_eq!(bytes, std::fs::read(&split).unwrap());
            assert!(run(&["eval", mode, "1", &full]).is_err());
            let other = if mode == "lora" { "nf4" } else { "lora" };
            assert!(run(&["eval", other, "0", &full]).is_err());
            let state = State::decode(&bytes, &format!("mn-adapter/v1/{mode}/0")).unwrap();
            assert_eq!(state.step, 20);
            let w = if mode == "nf4" {
                Packed::pack(&base(0)).unpack()
            } else {
                base(0)
            };
            // Independent scalar forward and simultaneous SGD reference.
            let mut reference = State::new();
            for step in 0..=20 {
                let mut next = State::new();
                next.a = reference.a;
                next.b = reference.b;
                let mut expected = 0.;
                for (k, x) in w.iter().enumerate() {
                    let (i, j) = (k / 4, k % 4);
                    let y = if i == j {
                        1.5
                    } else if i % 2 == j % 2 {
                        0.5
                    } else {
                        0.
                    };
                    let r = x + reference.a[i] * reference.b[j] - y;
                    expected += 0.5 * r * r;
                    next.a[i] -= 0.2 * r * reference.b[j];
                    next.b[j] -= 0.2 * r * reference.a[i];
                }
                if step == 20 {
                    assert!((expected - loss).abs() < 1e-12);
                    for i in 0..4 {
                        assert!((reference.a[i] - state.a[i]).abs() < 1e-12);
                        assert!((reference.b[i] - state.b[i]).abs() < 1e-12);
                    }
                }
                reference = next;
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
