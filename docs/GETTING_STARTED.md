# Getting Started with Mongolia (`.mn`) v1.0.0

## 1. Installation (Cargo-Free)

Install a prebuilt or self-hosted `mn` binary with zero Rust/Cargo dependency:

```bash
bash scripts/install.sh
mn --version
```

Verify self-update capability:

```bash
mn self-update /path/to/new-mn --dest /usr/local/bin/mn
```

## 2. Your First Bilingual Program

English and Mongolian Cyrillic keywords compile through the exact same canonical token path:

```mn
fn main() {
    let a: i64 = 19;
    let b: i64 = 23;
    print(a + b);
}
```

```mn
функц main() {
    хувьсагч а: бүхэл64 = 19;
    хувьсагч б: бүхэл64 = 23;
    хэвлэх(а + б);
}
```

Run it across any execution engine:

```bash
mn check hello.mn
mn run hello.mn --backend interpreter
mn run hello.mn --backend vm
mn run hello.mn --jit
mn build hello.mn --release -o hello
./hello
```

## 3. Tensors & Automatic Differentiation

```mn
import std::tensor as t;
fn sq(x: f64) -> f64 {
    return x * x;
}
fn main() {
    let a: Tensor<f64, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]];
    let b: Tensor<f64, [2, 2]> = [[2.0, 0.0], [1.0, 2.0]];
    print(t::sum(a @ b));
    print(grad(sq)(3.0));
}
```

## 4. Next Steps
- [Language Spec v1.0](SPEC_v1.0.md)
- [Compiler Architecture](COMPILER_ARCHITECTURE.md)
- [GPU Performance Guide](GPU_GUIDE.md)
- [AI Engine Guide](AI_ENGINE_GUIDE.md)
- [Ecosystem Guide](ECOSYSTEM_GUIDE.md)
