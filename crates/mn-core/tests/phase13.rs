use mn_core::{
    engine::{self, machine::Executable},
    frontend::{self, project::Sources},
};
fn project(s: &str, files: &[(&str, &str)]) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(s.into(), |n| {
        files
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, s)| s.to_string())
            .ok_or_else(|| n.to_owned())
    })
}
fn parity(s: &str, files: &[(&str, &str)], expected: &str) {
    let ast = project(s, files).unwrap();
    let p = engine::validate(&ast).unwrap();
    assert_eq!(p.run().unwrap(), expected);
    for opt in [true, false] {
        let image = p.mir().unwrap().compile(opt).unwrap();
        let wire = image.encode().unwrap();
        assert_eq!(Executable::decode(&wire).unwrap().run().unwrap(), expected);
    }
}
fn reject(s: &str, files: &[(&str, &str)], code: &str) {
    assert_eq!(
        project(s, files)
            .and_then(|a| engine::check(&a))
            .unwrap_err()
            .code,
        code
    );
}
#[test]
fn traits_modules_and_type_inference() {
    let lib="module tools::math;trait Double{fn apply(x:Self)->Self;}impl Double for i64{fn apply(x:i64)->i64{return x+x;}}pub fn twice<T:Double>(x:T)->T{return Double::apply(x);}";
    let files = [("tools::math", lib)];
    parity(
        "импорт tools::math гэж сан;функц main(){хэвлэх(сан::twice(21));}",
        &files,
        "42\n",
    );
    reject(
        "import tools::math;fn main(){print(math::twice(2.0));}",
        &files,
        "E_ARGUMENTS",
    );
    reject(
        "import tools::math;fn main(){print(math::twice<f64>(2));}",
        &files,
        "E_ARGUMENTS",
    );
    reject(
        &(lib.replace("module tools::math;", "")
            + "impl Double for i64{fn apply(x:i64)->i64{return x;}}fn main(){}"),
        &[],
        "E_COHERENCE",
    );
    reject(
        "trait R{fn f(x:Self)->Self;} impl R for i64{fn g(x:i64)->i64{return x;}}fn main(){}",
        &[],
        "E_TRAIT",
    );
    reject("fn bad<T>(x:T)->T{return 1;}fn main(){}", &[], "E_TYPE");
}
#[test]
fn nominal_module_access_and_exhaustive_dispatch() {
    let lib="pub struct Cell<T>{value:T}pub enum Side<T>{Left(T),Right(T)}pub fn wrap<T>(n:T)->Cell<T>{return Cell::new(n);}";
    let files = [("types", lib)];
    let src="import types as t;fn bad(x:i64)->i64{return x/0;}fn double(x:i64)->i64{return x+x;}fn main(){let a:t::Cell<i64>=t::wrap(21);let b:t::Side<i64>=t::Side::Right(a.value);print(match b{Right(k)=>double(k),Left(j)=>bad(j)});}";
    parity(src, &files, "42\n");
    let missing_arm = src.replace("Left(j)=>", "Right(j)=>");
    reject(missing_arm.as_str(), &files, "E_EXHAUSTIVE");
    let hidden_field = src.replace("a.value", "a.hidden");
    reject(hidden_field.as_str(), &files, "E_TYPE");
    reject(
        "struct A<T>{v:T}struct B<T>{v:T}fn main(){let x:B<i64>=A::new(1);}",
        &[],
        "E_TYPE",
    );
    reject(
        "import hidden;fn main(){let x:hidden::Secret<i64>=1;}",
        &[("hidden", "struct Secret<T>{v:T}")],
        "E_PRIVATE",
    );
    reject(
        "struct Recursive<T>{v:Recursive<T>}fn main(){}",
        &[],
        "E_PARSE",
    );
}
#[test]
fn collection_values_are_immutable_checked_and_ordered() {
    parity("import std::collections as c;import std::error as e;fn main(){let a:Array<i64,3>=[1,2,3];let v=c::vector(a);let w=c::push(v,4);print(c::len(v));print(c::sum(w));print(c::get(v,-1));print(c::get(v,3));let m=c::put(c::put(c::map(),3,7),1,9);print(c::put(m,3,0));print(e::unwrap_or(c::lookup(m,3),0));let s=c::insert(c::insert(c::set(),4),4);print(c::len(s));print(c::contains(s,4));}",&[],"3\n10\nNone\nNone\n{1: 9, 3: 0}\n7\n1\ntrue\n");
    reject("fn main(){let a:Array<i64,2>=[1];}", &[], "E_TYPE");
    reject(
        "import std::collections as c;fn main(){print(c::push(c::set(),3));}",
        &[],
        "E_TYPE",
    );
}
#[test]
fn propagate_returns_before_later_effects() {
    parity("import std::error as e;fn f(n:i64)->Result<i64,i64>{let x=e::checked_div(42,n)?;print(x);return e::ok(x+1);}fn g()->Option<i64>{let x=e::none()?;print(x);return e::some(x);}fn main(){print(f(2));print(f(0));print(g());print(e::code(f(0)));}",&[],"21\nOk(22)\nErr(1)\nNone\nSome(1)\n");
    reject(
        "import std::error as e;fn main(){let n=e::none()?;}",
        &[],
        "E_TYPE",
    );
}
#[test]
fn generated_vectors_and_fold_agree_with_integer_oracle() {
    for n in 0..32 {
        parity(&format!("импорт std::collections гэж сан;функц main(){{хэвлэх(сан::sum(сан::range({n})));}}"),&[],&format!("{}\n",n*(n-1)/2));
    }
}
#[test]
fn standard_tensor_and_string() {
    parity("import std::tensor as t;import std::string as s;import std::core;import std::math;fn main(){let a=t::transpose([[1.0,2.0,3.0],[4.0,5.0,6.0]]);print(a);print(t::rows(a));print(t::cols(a));print(t::sum(a));print(t::identity2()@t::ones2()+t::zeros2());print(core::identity(math::square(3)));print(s::chars(\"а😀\"));print(s::bytes(\"а😀\"));}",&[],"[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]\n3\n2\n21.0\n[[1.0, 1.0], [1.0, 1.0]]\n9\n2\n6\n");
}
#[test]
fn module_diagnostics_and_diamond() {
    let files = [
        ("a", "import leaf;pub fn x()->i64{return leaf::answer();}"),
        ("b", "import leaf;pub fn x()->i64{return leaf::answer();}"),
        ("leaf", "pub fn answer()->i64{return 21;}"),
    ];
    parity(
        "import a;import b;fn main(){print(a::x()+b::x());}",
        &files,
        "42\n",
    );
    reject(
        "import a;fn main(){}",
        &[("a", "import b;"), ("b", "import a;")],
        "E_MODULE_CYCLE",
    );
    reject("import a;import b as a;fn main(){}", &files, "E_DUPLICATE");
    reject(
        "import a;fn main(){a::x();}",
        &[("a", "fn x(){}")],
        "E_PRIVATE",
    );
    let mut map = Sources::default();
    let p = map
        .parse("import lib;fn main(){}".into(), |_| {
            Ok("функц буруу()->бүхэл64{буцаах үнэн;}".into())
        })
        .unwrap();
    let e = engine::check(&p).unwrap_err();
    let (path, text, local) = map.locate(&e).unwrap();
    assert_eq!(path, "lib");
    assert_eq!(&text[local.span.start..local.span.end], "үнэн");
}
#[test]
fn new_wire_format_limits_and_old_wire_compatibility() {
    for (s, version) in [
        ("fn main(){print(42);}", 1),
        ("fn main(){print([1,2]);}", 2),
    ] {
        let ast = project(s, &[]).unwrap();
        let image = engine::validate(&ast)
            .unwrap()
            .mir()
            .unwrap()
            .compile(false)
            .unwrap();
        let mut bytes = image.encode().unwrap();
        assert_eq!(bytes[4], version);
        assert!(image.disassemble().starts_with(&format!("MNBC {version}")));
        if version == 2 {
            bytes[4] = 1;
            assert!(Executable::decode(&bytes).is_err());
        }
    }
    let p = project(
        "import std::collections as c;fn main(){print(c::range(4097));}",
        &[],
    )
    .unwrap();
    let p = engine::validate(&p).unwrap();
    let e = p.run().unwrap_err();
    assert_eq!(e.code, "E_LIMIT");
    assert_eq!(
        p.mir().unwrap().compile(true).unwrap().run().unwrap_err(),
        e
    );
}
#[test]
fn bilingual_nominal_hir() {
    let en="struct Boxed<T>{value:T}enum Side<T>{A(T),B(T)}fn id<T>(x:T)->T{return x;}fn main(){let cell=Boxed::new(3);let s=Side::B(cell.value);print(match s{A(n)=>id(n),B(k)=>id(k)});}";
    let mn="бүтэц Сав<Т>{утга:Т}тоочилт Тал<Т>{Нэг(Т),Хоёр(Т)}функц буцаа<Т>(тоо:Т)->Т{буцаах тоо;}функц main(){хувьсагч сав=Сав::new(3);хувьсагч тал=Тал::Хоёр(сав.утга);хэвлэх(тохируулах тал{Нэг(н)=>буцаа(н),Хоёр(к)=>буцаа(к)});}";
    let dump = |s| {
        engine::validate(&project(s, &[]).unwrap())
            .unwrap()
            .hir_dump()
    };
    assert_eq!(dump(en), dump(mn));
    parity(mn, &[], "3\n");
}

#[test]
fn private_edges_and_reexported_types() {
    let lib = "pub struct Amount<T>{value:T}pub fn twice(x:i64)->i64{return x+x;}";
    let root="import facade;fn main(){let a:facade::math::Amount<i64>=facade::math::Amount::new(21);print(facade::math::twice(a.value));}";
    parity(
        root,
        &[("facade", "pub import lib as math;"), ("lib", lib)],
        "42\n",
    );
    reject(
        root,
        &[("facade", "import lib as math;"), ("lib", lib)],
        "E_PRIVATE",
    );
    reject(
        "import lib;fn main(){}",
        &[(
            "lib",
            "struct Hidden<T>{v:T}pub fn leak()->Hidden<i64>{return Hidden::new(0);}",
        )],
        "E_PRIVATE",
    );
}
#[test]
fn effects_follow_calls_including_cycles() {
    let ast = project(
        "fn main(){f();}fn f(){g();}fn g(){print(0);f();}fn sq(x:f64)->f64{return x*x;}",
        &[],
    )
    .unwrap();
    let summaries = engine::validate(&ast).unwrap().function_effects();
    assert!(summaries[..3].iter().all(|s| s.may_print));
    assert!(!summaries[3].may_print);
    assert_eq!(summaries[3].numerical_ops, ["real.mul"]);
}
#[test]
fn iteration_order_scope_and_callback_effects() {
    let s="импорт std::collections гэж сан;функц үз(н:бүхэл64){хэвлэх(н);}функц main(){бүр тоо дотор сан::range(3){үз(тоо);}for n in []{үз(n);}хэвлэх(42);}";
    parity(s, &[], "0\n1\n2\n42\n");
    reject(
        "fn f(n:i64)->i64{return n;}fn main(){for x in [1]{f(x);}}",
        &[],
        "E_TYPE",
    );
    reject(
        "fn f(n:i64){}fn main(){for x in [1]{f(x);}print(x);}",
        &[],
        "E_NAME",
    );
    let p = project("fn f(x:i64){print(x);}fn main(){for x in [1]{f(x);}}", &[]).unwrap();
    assert!(engine::validate(&p).unwrap().function_effects()[1].may_print);
}
