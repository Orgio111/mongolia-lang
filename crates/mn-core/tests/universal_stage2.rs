use mn_core::{engine, frontend};

fn run_both(src: &str) -> String {
    let mut sources = frontend::project::Sources::default();
    let prog = sources
        .parse(src.into(), |m| Err(format!("missing module {m}")))
        .expect("parse");
    let checked = engine::validate(&prog).expect("validate");
    let interp_out = checked.run().expect("interpreter run");
    let mir = checked.mir().expect("mir");
    let image = mir.compile(true).expect("compile");
    let bytes = image.encode().expect("encode");
    let decoded = engine::machine::Executable::decode(&bytes).expect("decode MNBC");
    let vm_out = decoded.run().expect("vm run");
    assert_eq!(interp_out, vm_out, "interpreter and VM output mismatch");
    interp_out
}

#[test]
fn comptime_folding_and_dimensions_en_and_mn() {
    let en = r#"
comptime fn double(x: i64) -> i64 {
    return x * 2;
}
comptime let N: i64 = double(2);
fn main() {
    let v = comptime { N + 10 };
    let t: Tensor<f64, [2, N]> = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
    print(v);
    print(t);
}
"#;
    let mn = r#"
компиляцийн функц double(x: бүхэл64) -> бүхэл64 {
    буцаах x * 2;
}
компиляцийн хувьсагч N: бүхэл64 = double(2);
функц main() {
    хувьсагч v = компиляцийн { N + 10 };
    хувьсагч t: Тензор<бодит64, [2, N]> = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
    хэвлэх(v);
    хэвлэх(t);
}
"#;
    let out_en = run_both(en);
    let out_mn = run_both(mn);
    assert_eq!(out_en, out_mn);
    assert_eq!(out_en, "14\n[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]\n");
}

#[test]
fn comptime_rejects_div_zero_and_non_const() {
    let div_zero = "comptime let BAD = 10 / 0; fn main() {}";
    assert_eq!(frontend::parse(div_zero).unwrap_err().code, "E_COMPTIME");

    let non_const = "fn main() { let x = 5; let y = comptime { x + 1 }; print(y); }";
    assert_eq!(frontend::parse(non_const).unwrap_err().code, "E_COMPTIME");
}

#[test]
fn memory_placement_and_allocator_builtins_both_backends() {
    let src = r#"
import std::mem;
import std::collections;
fn main() {
    let a: Allocator = mem::stack();
    let b: Allocator = mem::arena();
    let v = mem::alloc_vec(b, 4);
    @stack let small: i64 = 42;
    @gpu let mat: Tensor<f64, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]];
    print(a);
    print(b);
    print(collections::len(v));
    print(small);
    print(mat);
}
"#;
    let out = run_both(src);
    assert_eq!(
        out,
        "Allocator(stack)\nAllocator(arena)\n4\n42\n[[1.0, 2.0], [3.0, 4.0]]\n"
    );
}

#[test]
fn memory_placement_rejects_invalid_gpu_and_stack_bindings() {
    let bad_gpu = r#"
fn main() {
    @gpu let s: string = "not on gpu";
    print(s);
}
"#;
    let prog = frontend::parse(bad_gpu).unwrap();
    assert_eq!(engine::validate(&prog).err().unwrap().code, "E_ALLOCATOR");

    let bad_stack = r#"
import std::collections;
fn main() {
    @stack let m = collections::map();
    print(m);
}
"#;
    let mut sources = frontend::project::Sources::default();
    let prog = sources
        .parse(bad_stack.into(), |m| Err(format!("missing {m}")))
        .unwrap();
    assert_eq!(engine::validate(&prog).err().unwrap().code, "E_ALLOCATOR");
}
