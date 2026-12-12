use mn_core::{
    engine::{self, machine::Executable},
    frontend::{self, project::Sources, Type},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn parity(source: &str, expected: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected, "reference runtime");

    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(executable.run().unwrap(), expected, "optimize={optimize}");
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "round trip optimize={optimize}"
        );
    }
}

fn reject(source: &str, code: &str) {
    let error = parse_source(source)
        .and_then(|program| engine::check(&program))
        .expect_err("source must be rejected");
    assert_eq!(error.code, code, "unexpected diagnostic: {error:?}");
}

#[test]
fn english_and_mongolian_elementwise_tensor_operations_have_parity() {
    parity(
        "fn main(){let a=[[1.0,2.0],[3.0,4.0]];let b=[[4.0,3.0],[2.0,1.0]];print(a+b);print(a-b);print(a*b);print(a/b);}",
        "[[5.0, 5.0], [5.0, 5.0]]\n[[-3.0, -1.0], [1.0, 3.0]]\n[[4.0, 6.0], [6.0, 4.0]]\n[[0.25, 0.6666666666666666], [1.5, 4.0]]\n",
    );
    parity(
        "функц main(){хувьсагч а=[[1.0,2.0],[3.0,4.0]];хувьсагч б=[[4.0,3.0],[2.0,1.0]];хэвлэх(а+б);хэвлэх(а-б);хэвлэх(а*б);хэвлэх(а/б);}",
        "[[5.0, 5.0], [5.0, 5.0]]\n[[-3.0, -1.0], [1.0, 3.0]]\n[[4.0, 6.0], [6.0, 4.0]]\n[[0.25, 0.6666666666666666], [1.5, 4.0]]\n",
    );
}

#[test]
fn rectangular_matmul_transpose_and_sum_have_backend_parity() {
    parity(
        "import std::tensor as t;fn main(){let product=[[1.0,2.0,3.0],[4.0,5.0,6.0]]@[[7.0,8.0],[9.0,10.0],[11.0,12.0]];print(product);print(t::transpose(product));print(t::sum(product));}",
        "[[58.0, 64.0], [139.0, 154.0]]\n[[58.0, 139.0], [64.0, 154.0]]\n415.0\n",
    );
}

#[test]
fn tensor_annotations_and_reads_preserve_the_static_rank_two_contract() {
    parity(
        "fn echo(value:Tensor<f64,[2,3]>)->Tensor<f64,[2,3]>{return value;}fn main(){let matrix:Tensor<f64,[2,3]>=[[1.0,2.0,3.0],[4.0,5.0,6.0]];print(echo(matrix));print(matrix);}",
        "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n",
    );
}

#[test]
fn incompatible_matmul_shapes_are_rejected_before_execution() {
    reject("fn main(){print([[1.0,2.0]]@[[1.0,2.0]]);}", "E_SHAPE");
    reject(
        "fn main(){let left:[[f64;2]]=[[1.0,2.0]];print(left);}",
        "E_TYPE",
    );
}

#[test]
fn ragged_integer_and_annotation_mismatch_tensors_are_rejected() {
    reject("fn main(){print([[1.0],[2.0,3.0]]);}", "E_SHAPE");
    reject("fn main(){print([[1,2]]);}", "E_TYPE");
    reject(
        "fn main(){let value:Tensor<f64,[1,2]>=[[1.0,2.0,3.0]];print(value);}",
        "E_TYPE",
    );
}

#[test]
fn invalid_external_tensor_types_fail_checked_validation() {
    let mut zero = parse_source("fn f(value:Tensor<f64,[1,2]>){}fn main(){}").unwrap();
    zero[0].params[0].1 = Type::Tensor(0, 2);
    assert_eq!(engine::check(&zero).unwrap_err().code, "E_SHAPE");
    assert_eq!(engine::run(&zero).unwrap_err().code, "E_SHAPE");

    let mut too_large = parse_source("fn f(value:Tensor<f64,[1,2]>){}fn main(){}").unwrap();
    too_large[0].params[0].1 = Type::Tensor(1_000_001, 1);
    assert_eq!(engine::check(&too_large).unwrap_err().code, "E_LIMIT");

    let mut overflowing = parse_source("fn f(value:Tensor<f64,[1,2]>){}fn main(){}").unwrap();
    overflowing[0].params[0].1 = Type::Tensor(usize::MAX, 2);
    assert_eq!(engine::check(&overflowing).unwrap_err().code, "E_LIMIT");
}

#[test]
fn dynamic_and_n_dimensional_tensor_syntax_stays_explicitly_rejected() {
    let dynamic =
        parse_source("fn main(){let value:Tensor<f64,[rows,2]>=[[1.0,2.0]];print(value);}")
            .unwrap_err();
    assert_eq!(dynamic.code, "E_SHAPE");

    let n_dimensional =
        parse_source("fn main(){let value:Tensor<f64,[1,1,1]>=[[[1.0]]];print(value);}")
            .unwrap_err();
    assert_eq!(n_dimensional.code, "E_PARSE");
}

#[test]
fn tensor_move_and_mnbc_version_remain_compatible_with_c05() {
    parity(
        "fn main(){let value=[[1.0,2.0]];print(move value);}",
        "[[1.0, 2.0]]\n",
    );
    let program = parse_source("fn main(){let value=[[1.0,2.0]];print(move value);}").unwrap();
    let bytes = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x06\x00");
}
