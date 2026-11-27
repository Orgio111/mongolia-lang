//! One synchronous transaction with the trusted sibling CUDA worker.
use super::{error, Error, Span};
use std::{
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

#[derive(Clone, Copy)]
pub(super) enum Worker<'a> {
    Cuda(&'a Path),
    WebGpu(&'a Path),
}

pub(super) fn compute(
    worker: Worker<'_>,
    header: [usize; 4],
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    span: &Span,
) -> Result<(), Error> {
    let (path, code) = match worker {
        Worker::Cuda(path) => (path, "E_CUDA"),
        Worker::WebGpu(path) if header[0] == 7 => (path, "E_WEBGPU"),
        Worker::WebGpu(_) => {
            return Err(error(
                span,
                "E_WEBGPU",
                "portable worker supports tensor transpose only",
            ))
        }
    };
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| error(span, code, e.to_string()))?;
    let transfer = (|| -> std::io::Result<()> {
        let pipe = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("missing input pipe"))?;
        let mut writer = BufWriter::new(pipe);
        writer.write_all(b"MNG1")?;
        for value in header {
            writer.write_all(
                &u32::try_from(value)
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            )?;
        }
        for x in a.iter().chain(b) {
            writer.write_all(&x.to_le_bytes())?;
        }
        writer.flush()?;
        drop(writer);
        let mut reader = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| std::io::Error::other("missing output pipe"))?,
        );
        for x in out {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes)?;
            *x = f64::from_le_bytes(bytes);
        }
        if reader.read(&mut [0])? != 0 {
            return Err(std::io::Error::other("unexpected device worker output"));
        }
        Ok(())
    })();
    if transfer.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().map_err(|e| error(span, code, e.to_string()))?;
    transfer.map_err(|e| error(span, code, format!("device worker {status}: {e}")))?;
    if !status.success() {
        return Err(error(span, code, status.to_string()));
    }
    Ok(())
}
