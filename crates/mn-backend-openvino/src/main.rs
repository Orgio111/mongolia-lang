fn run() -> Result<(), String> {
    use mn_backend_openvino::{devices, submit, Tensor};
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["devices"] {
        for d in devices()? {
            println!("{d}");
        }
        return Ok(());
    }
    let [path, device, shape, values] = args.as_slice() else {
        return Err("usage: mn-infer devices | MODEL DEVICE DIM[,DIM] F32[,F32]".into());
    };
    let dims = shape
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid dimensions")?;
    let data = values
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid input")?;
    let output = submit(
        path.clone(),
        device.clone(),
        std::env::var("MN_OV_CACHE").unwrap_or_default(),
        Tensor { shape: dims, data },
    )
    .map_err(|e| e.to_string())?
    .join()
    .map_err(|_| "inference thread failed")??;
    println!("{:?} {:?}", output.shape, output.data);
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1)
    }
}
