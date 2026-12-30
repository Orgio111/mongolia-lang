//! Atomic, CRC-32 checksummed `MNMF` full-state checkpointing for `TransformerModel`.
//! Saves weights, AdamW `m`/`v` moments, learning rate, step counter, and RNG state
//! via temp-file write -> `sync_all()` -> `fs::rename()`.

use crate::transformer::{TransformerConfig, TransformerModel};
use mn_core::model_format::{read_model, write_model, Model, TensorRecord};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

pub const ARCH_TRANSFORMER_V1: &str = "mn-transformer/v1";
static SERIAL: AtomicU64 = AtomicU64::new(0);

fn encode_u64(v: u64) -> Vec<f64> {
    let hi = (v >> 32) as u32;
    let lo = (v & 0xffff_ffff) as u32;
    vec![f64::from(hi), f64::from(lo)]
}

fn decode_u64(slice: &[f64], name: &str) -> Result<u64, String> {
    if slice.len() != 2 {
        return Err(format!("invalid u64 field {name}"));
    }
    let hi = slice[0];
    let lo = slice[1];
    if !hi.is_finite()
        || !lo.is_finite()
        || hi.fract() != 0.0
        || lo.fract() != 0.0
        || !(0.0..=f64::from(u32::MAX)).contains(&hi)
        || !(0.0..=f64::from(u32::MAX)).contains(&lo)
    {
        return Err(format!("corrupt u64 field {name}"));
    }
    Ok(((hi as u64) << 32) | (lo as u64))
}

fn f32_to_f64_vec(src: &[f32]) -> Vec<f64> {
    src.iter().map(|&x| f64::from(x)).collect()
}

fn f64_to_f32_vec(src: &[f64], name: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(src.len());
    for &x in src {
        if !x.is_finite() {
            return Err(format!("non-finite value in {name}"));
        }
        let f = x as f32;
        if !f.is_finite() {
            return Err(format!("f32 overflow in {name}"));
        }
        out.push(f);
    }
    Ok(out)
}

/// Atomically serialize full `TransformerModel` state to a checksummed `MNMF` file.
pub fn save_atomic(path: &Path, model: &TransformerModel) -> Result<(), String> {
    let cfg = model.cfg;
    let params = model.get_params();
    let cfg_vec = vec![
        cfg.vocab_size as f64,
        cfg.d_model as f64,
        cfg.n_heads as f64,
        cfg.n_kv_heads as f64,
        cfg.d_ff as f64,
        cfg.n_layers as f64,
        cfg.max_seq as f64,
        f64::from(cfg.rope_theta),
        f64::from(cfg.rms_eps),
    ];
    let payload = Model {
        architecture: ARCH_TRANSFORMER_V1.into(),
        tensors: vec![
            TensorRecord {
                name: "config".into(),
                shape: vec![cfg_vec.len() as u64],
                data: cfg_vec,
            },
            TensorRecord {
                name: "params".into(),
                shape: vec![params.len() as u64],
                data: f32_to_f64_vec(&params),
            },
            TensorRecord {
                name: "adam_m".into(),
                shape: vec![model.adam_m.len() as u64],
                data: f32_to_f64_vec(&model.adam_m),
            },
            TensorRecord {
                name: "adam_v".into(),
                shape: vec![model.adam_v.len() as u64],
                data: f32_to_f64_vec(&model.adam_v),
            },
            TensorRecord {
                name: "step".into(),
                shape: vec![2],
                data: encode_u64(model.step),
            },
            TensorRecord {
                name: "rng_state".into(),
                shape: vec![2],
                data: encode_u64(model.rng_state),
            },
            TensorRecord {
                name: "lr".into(),
                shape: vec![1],
                data: vec![f64::from(model.last_lr)],
            },
        ],
    };
    let bytes = write_model(&payload).map_err(|e| e.to_string())?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("checkpoint.mnmf");
    let seq = SERIAL.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    let write_res = file.write_all(&bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Load and strictly validate an atomic `MNMF` full-state `TransformerModel` checkpoint.
pub fn load_atomic(path: &Path) -> Result<TransformerModel, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let m = read_model(&bytes, &[ARCH_TRANSFORMER_V1]).map_err(|e| e.to_string())?;
    let get = |name: &str| {
        m.tensor(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    };
    let cfg_t = get("config")?;
    if cfg_t.data.len() != 9 {
        return Err("invalid transformer config length".into());
    }
    let as_usize = |x: f64| -> Result<usize, String> {
        if !x.is_finite() || x.fract() != 0.0 || x < 1.0 {
            return Err("invalid transformer config dimension".into());
        }
        Ok(x as usize)
    };
    let cfg = TransformerConfig {
        vocab_size: as_usize(cfg_t.data[0])?,
        d_model: as_usize(cfg_t.data[1])?,
        n_heads: as_usize(cfg_t.data[2])?,
        n_kv_heads: as_usize(cfg_t.data[3])?,
        d_ff: as_usize(cfg_t.data[4])?,
        n_layers: as_usize(cfg_t.data[5])?,
        max_seq: as_usize(cfg_t.data[6])?,
        rope_theta: cfg_t.data[7] as f32,
        rms_eps: cfg_t.data[8] as f32,
    };
    let mut model = TransformerModel::new(cfg, 0)?;
    let params = f64_to_f32_vec(&get("params")?.data, "params")?;
    let adam_m = f64_to_f32_vec(&get("adam_m")?.data, "adam_m")?;
    let adam_v = f64_to_f32_vec(&get("adam_v")?.data, "adam_v")?;
    if adam_m.len() != model.param_count() || adam_v.len() != model.param_count() {
        return Err("optimizer moment length mismatch".into());
    }
    if adam_v.iter().any(|&v| v < 0.0) {
        return Err("negative second moment in checkpoint".into());
    }
    let step = decode_u64(&get("step")?.data, "step")?;
    let rng_state = decode_u64(&get("rng_state")?.data, "rng_state")?;
    let lr_t = get("lr")?;
    if lr_t.data.len() != 1 || !lr_t.data[0].is_finite() {
        return Err("invalid learning rate in checkpoint".into());
    }
    model.set_params(&params)?;
    model.adam_m = adam_m;
    model.adam_v = adam_v;
    model.step = step;
    model.rng_state = rng_state;
    model.last_lr = lr_t.data[0] as f32;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_checkpoint_resumes_bit_for_bit_and_rejects_corruption() {
        let cfg = TransformerConfig {
            vocab_size: 16,
            d_model: 4,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 8,
            n_layers: 1,
            max_seq: 16,
            rope_theta: 1000.0,
            rms_eps: 1e-5,
        };
        let tokens = vec![1, 2, 3, 4, 5];
        let targets = vec![2, 3, 4, 5, 6];

        // Uninterrupted 6-step run.
        let mut continuous = TransformerModel::new(cfg, 321).unwrap();
        let mut cont_loss = 0.0f32;
        for _ in 0..6 {
            let (l, g) = continuous.forward_backward_ce(&tokens, &targets).unwrap();
            cont_loss = l;
            continuous.adamw_step(&g, 0.02, 0.01).unwrap();
        }

        // Split 3 + save + load + 3 run.
        let mut split = TransformerModel::new(cfg, 321).unwrap();
        for _ in 0..3 {
            let (_, g) = split.forward_backward_ce(&tokens, &targets).unwrap();
            split.adamw_step(&g, 0.02, 0.01).unwrap();
        }
        let ckpt = std::env::temp_dir().join(format!(
            "mn-atomic-ckpt-{}-{}.mnmf",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        save_atomic(&ckpt, &split).unwrap();
        let mut resumed = load_atomic(&ckpt).unwrap();
        assert_eq!(resumed.step, 3);
        assert_eq!(resumed.rng_state, split.rng_state);
        assert_eq!(resumed.last_lr, split.last_lr);

        let mut split_loss = 0.0f32;
        for _ in 0..3 {
            let (l, g) = resumed.forward_backward_ce(&tokens, &targets).unwrap();
            split_loss = l;
            resumed.adamw_step(&g, 0.02, 0.01).unwrap();
        }
        assert_eq!(split_loss, cont_loss);
        assert_eq!(resumed.get_params(), continuous.get_params());
        assert_eq!(resumed.adam_m, continuous.adam_m);
        assert_eq!(resumed.adam_v, continuous.adam_v);

        // Corrupt 1 byte -> must reject.
        let mut raw = fs::read(&ckpt).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0x01;
        fs::write(&ckpt, &raw).unwrap();
        assert!(load_atomic(&ckpt).is_err());
        let _ = fs::remove_file(&ckpt);
    }
}
