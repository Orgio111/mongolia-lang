use mn_core::{engine, frontend::project::Sources};

type Matrix = Vec<Vec<f64>>;

fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    (0..rows)
        .map(|i| {
            (0..cols)
                .map(|j| (((i + 3) * (j + seed + 2) + seed * j * j) % 23) as f64 / 20.0 - 0.55)
                .collect()
        })
        .collect()
}

fn run(x: &Matrix, weights: &[Matrix]) -> Vec<f64> {
    let bindings: String = weights
        .iter()
        .enumerate()
        .map(|(i, m)| format!("let w{i} = {m:?};"))
        .collect();
    let src = format!(
        "import std::ai::transformer as tr; import std::tensor as t;
        fn main() {{ {bindings} let logits = tr::forward({x:?},w0,w1,w2,w3,w4,w5,w6,w7); let mut i = 0;
        while i < 12 {{ print(t::get(logits,i)); i = i + 1; }} }}"
    );
    let program = Sources::default()
        .parse(src, |p| Err(format!("unexpected {p}")))
        .unwrap();
    let checked = engine::validate(&program).unwrap();
    let out = checked.run().unwrap();
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        assert_eq!(out, mir.compile(optimize).unwrap().run().unwrap());
    }
    out.lines().map(|s| s.parse().unwrap()).collect()
}

fn project(x: &[f64], w: &Matrix) -> Vec<f64> {
    (0..w[0].len())
        .map(|j| x.iter().zip(w).map(|(a, row)| a * row[j]).sum())
        .collect()
}
fn norm(x: &[f64]) -> Vec<f64> {
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / 8.0 + 1e-5).sqrt();
    x.iter().map(|v| v / rms).collect()
}
fn rotate(pair: &[f64], pos: usize) -> [f64; 2] {
    let (s, c) = (pos as f64).sin_cos();
    [pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c]
}

// Decode only the last position of a prefix, using absolute rotations and two-pass softmax.
fn decode(prefix: &[Vec<f64>], w: &[Matrix]) -> Vec<f64> {
    let pos = prefix.len() - 1;
    let q = project(&norm(&prefix[pos]), &w[0]);
    let mut ctx = [0.0; 8];
    for h in 0..4 {
        let query = rotate(&q[2 * h..], pos);
        let kv = 2 * (h / 2);
        let scores: Vec<_> = prefix
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let key = rotate(&project(&norm(row), &w[1])[kv..], i);
                (query[0] * key[0] + query[1] * key[1]) / 2f64.sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass: f64 = scores.iter().map(|s| (s - max).exp()).sum();
        for (row, s) in prefix.iter().zip(scores) {
            let v = project(&norm(row), &w[2]);
            for d in 0..2 {
                ctx[2 * h + d] += (s - max).exp() / mass * v[kv + d];
            }
        }
    }
    let mut hidden = prefix[pos].clone();
    for (a, b) in hidden.iter_mut().zip(project(&ctx, &w[3])) {
        *a += b;
    }
    let f = norm(&hidden);
    let ff: Vec<_> = project(&f, &w[4])
        .into_iter()
        .zip(project(&f, &w[5]))
        .map(|(g, u)| g * u / (1.0 + (-g).exp()))
        .collect();
    for (a, b) in hidden.iter_mut().zip(project(&ff, &w[6])) {
        *a += b;
    }
    project(&norm(&hidden), &w[7])
}

fn weights() -> Vec<Matrix> {
    [8, 4, 4, 8, 8, 8, 8, 4]
        .into_iter()
        .enumerate()
        .map(|(i, n)| matrix(8, n, i + 1))
        .collect()
}

#[test]
fn large_scores_and_zero_row() {
    let mut w = weights();
    for value in w[..2].iter_mut().flatten().flatten() {
        *value *= 1000.0;
    }
    let mut x = matrix(3, 8, 10);
    x[0].fill(0.0);
    let logits = run(&x, &w);
    assert_eq!(logits[..4], [0.0; 4]);
    for pos in 1..3 {
        for (j, expected) in decode(&x[..=pos], &w).into_iter().enumerate() {
            assert!((logits[4 * pos + j] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn causal_prefix_parity() {
    let w = weights();
    let x = matrix(3, 8, 10);
    let logits = run(&x, &w);
    assert_eq!(logits.len(), 12);
    for pos in 0..3 {
        for (j, expected) in decode(&x[..=pos], &w).into_iter().enumerate() {
            let actual = logits[4 * pos + j];
            assert!(
                (actual - expected).abs() < 1e-10,
                "{pos}:{j} {actual} vs {expected}"
            );
        }
    }
    for pos in 1..3 {
        let mut changed = x.clone();
        changed[pos].fill(0.0);
        let other = run(&changed, &w);
        assert_eq!(logits[..4 * pos], other[..4 * pos]);
        assert_ne!(logits[4 * pos..4 * pos + 4], other[4 * pos..4 * pos + 4]);
    }
}
