use mn_core::{
    engine::{self, machine::Executable},
    frontend::{project::Sources, Error, Program},
};

fn parse_source(source: &str) -> Result<Program, Error> {
    let mut sources = Sources::default();
    sources.parse(source.to_owned(), |_| {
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

fn runtime_error(source: &str, code: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap_err().code, code, "reference runtime");

    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(
            executable.run().unwrap_err().code,
            code,
            "optimize={optimize}"
        );
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded)
                .unwrap()
                .run()
                .unwrap_err()
                .code,
            code,
            "round trip optimize={optimize}"
        );
    }
}

fn reject(source: &str, code: &str) {
    let result = parse_source(source).and_then(|program| engine::check(&program));
    assert_eq!(result.unwrap_err().code, code);
}

#[test]
fn documented_standard_library_surface_has_backend_parity() {
    parity(
        "import std::core as core;import std::math as math;import std::tensor as t;import std::collections as c;import std::string as s;import std::error as e;import std::nn as nn;fn main(){core::assert(true);print(core::identity(math::square(3)));print(core::identity(2.5));print(core::identity(true));print(core::identity(\"ok\"));print(math::square(2.5));let a:Array<i64,3>=[1,2,3];let v=c::push(c::vector(a),4);print(c::len(v));print(c::get(v,1));print(c::get(v,9));print(c::sum(c::range(4)));let m=c::put(c::put(c::map(),3,7),1,9);print(m);print(c::lookup(m,3));let set=c::insert(c::insert(c::set(),4),4);print(c::len(set));print(c::contains(set,4));print(s::chars(\"а😀\"));print(s::bytes(\"а😀\"));print(e::some(5));print(e::none());print(e::is_some(e::some(5)));print(e::is_some(e::none()));print(e::unwrap_or(e::none(),9));print(e::ok(7));print(e::err(3));print(e::is_ok(e::ok(7)));print(e::is_ok(e::err(3)));print(e::recover(e::err(3),9));print(e::code(e::err(3)));print(e::code(e::ok(7)));print(e::checked_div(42,2));print(e::checked_div(42,0));let matrix=t::transpose([[1.0,2.0,3.0],[4.0,5.0,6.0]]);print(t::zeros2());print(t::ones2());print(t::identity2());print(matrix);print(t::sum(matrix));print(t::rows(matrix));print(t::cols(matrix));print(nn::dense(2.0,3.0,4.0));print(nn::square(3.0));print(nn::squared_error(5.0,2.0));print(nn::mlp([[1.0],[2.0],[3.0],[4.0],[5.0],[6.0],[7.0]],1.0));}",
        "9\n2.5\ntrue\nok\n6.25\n4\nSome(2)\nNone\n6\n{1: 9, 3: 7}\nSome(7)\n1\ntrue\n2\n6\nSome(5)\nNone\ntrue\nfalse\n9\nOk(7)\nErr(3)\ntrue\nfalse\n9\nSome(3)\nNone\nOk(21)\nErr(1)\n[[0.0, 0.0], [0.0, 0.0]]\n[[1.0, 1.0], [1.0, 1.0]]\n[[1.0, 0.0], [0.0, 1.0]]\n[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]\n21.0\n3\n2\n10.0\n9.0\n9.0\n346.0\n",
    );
}

#[test]
fn bilingual_standard_library_calls_match_english_semantics() {
    parity(
        "импорт std::collections гэж сан;импорт std::math гэж математик;функц main(){хэвлэх(сан::sum(сан::range(4)));хэвлэх(математик::square(6));}",
        "6\n36\n",
    );
}

#[test]
fn standard_library_runtime_limits_and_errors_are_deterministic() {
    runtime_error(
        "import std::collections as c;fn main(){print(c::range(4097));}",
        "E_LIMIT",
    );
    runtime_error(
        "import std::collections as c;fn main(){print(c::range(-1));}",
        "E_LIMIT",
    );
    runtime_error(
        "import std::collections as c;fn main(){print(c::sum([9223372036854775807,1]));}",
        "E_OVERFLOW",
    );
    runtime_error(
        "import std::core as core;fn main(){core::assert(false);}",
        "E_ASSERT",
    );
}

#[test]
fn standard_library_rejects_invalid_types_shapes_and_unimplemented_modules() {
    reject(
        "import std::collections as c;fn main(){print(c::push(c::set(),3));}",
        "E_TYPE",
    );
    reject(
        "import std::error as e;fn main(){print(e::unwrap_or(e::ok(1),0));}",
        "E_TYPE",
    );
    reject(
        "import std::error as e;fn main(){print(e::recover(e::some(1),0));}",
        "E_TYPE",
    );
    reject(
        "import std::tensor as t;fn main(){print(t::transpose([[1,2]]));}",
        "E_TYPE",
    );
    reject(
        "import std::nn as nn;fn main(){print(nn::mlp([[1.0,2.0,3.0,4.0,5.0,6.0,7.0]],1.0));}",
        "E_ARGUMENTS",
    );
    reject("import std::io;fn main(){}", "E_MODULE");
}

#[test]
fn string_byte_at_exposes_utf8_bytes_without_panicking_on_bad_indexes() {
    parity(
        "import std::string as s;import std::error as e;fn main(){print(s::byte_at(\"а\",0));print(s::byte_at(\"а\",1));print(s::byte_at(\"а\",2));print(s::byte_at(\"а\",-1));print(e::unwrap_or(s::byte_at(\"а\",1),-1));}",
        "Some(208)\nSome(176)\nNone\nNone\n176\n",
    );
    parity(
        "импорт std::string гэж сан;функц main(){хэвлэх(сан::byte_at(\"а\",0));}",
        "Some(208)\n",
    );
    reject(
        "import std::string as s;fn main(){print(s::byte_at(\"а\",\"0\"));}",
        "E_TYPE",
    );
    reject(
        "import std::string as s;fn main(){print(s::byte_at(1,0));}",
        "E_TYPE",
    );
}

#[test]
fn checked_div_reports_signed_overflow_as_result_data() {
    parity(
        "import std::error as e;fn main(){print(e::checked_div(-9223372036854775807-1,-1));}",
        "Err(2)\n",
    );
}
