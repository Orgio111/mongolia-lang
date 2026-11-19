//! Link local modules and finite scalar specializations before constructing typed HIR.
use super::{
    error, lex, parser, Error, Expr, ExprKind, Function, Program, Span, Stmt, Token, Type,
    MAX_SOURCE_BYTES,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) fn scalar(t: &Type) -> Option<&'static str> {
    match t {
        Type::I64 => Some("i64"),
        Type::F64 => Some("f64"),
        Type::String => Some("string"),
        Type::Bool => Some("bool"),
        _ => None,
    }
}
pub(super) struct Candidate {
    pub f: Function,
    pub public: bool,
    pub argument: Option<Type>,
    pub bound: Option<String>,
    pub implementation: Option<(String, String, Type)>,
}
pub(super) struct Import {
    pub public: bool,
    pub path: String,
    pub alias: String,
    pub span: Span,
}
#[derive(Default)]
pub(super) struct Unit {
    pub declarations: Vec<super::nominal::Declaration>,
    pub functions: Vec<Candidate>,
    pub traits: BTreeMap<String, String>,
    pub imports: Vec<Import>,
}
#[derive(Default)]
pub struct Sources {
    files: Vec<(usize, String, String)>,
    bytes: usize,
}
impl Sources {
    /// Locate an original file and return an error with file-relative UTF-8 offsets.
    pub fn locate(&self, err: &Error) -> Option<(&str, &str, Error)> {
        let i = self
            .files
            .partition_point(|(base, _, _)| *base <= err.span.start)
            .checked_sub(1)?;
        let (base, path, text) = &self.files[i];
        let mut local = err.clone();
        local.span = Span {
            start: err.span.start - base,
            end: err.span.end.saturating_sub(*base).min(text.len()),
        };
        Some((path, text, local))
    }
    pub fn parse(
        &mut self,
        root: String,
        mut read: impl FnMut(&str) -> Result<String, String>,
    ) -> Result<Program, Error> {
        *self = Self::default();
        let mut units = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let tokens = lex(&root);
        if tokens.as_ref().is_ok_and(|ts| !parser::extended(ts)) {
            self.files.push((0, String::new(), root));
            return parser::parse_tokens(tokens?);
        }
        self.load("", root, Some(tokens), &mut units, &mut visiting, &mut read)?;
        link(units)
    }
    fn load(
        &mut self,
        path: &str,
        text: String,
        cached: Option<Result<Vec<Token>, Error>>,
        units: &mut BTreeMap<String, Unit>,
        visiting: &mut BTreeSet<String>,
        read: &mut impl FnMut(&str) -> Result<String, String>,
    ) -> Result<(), Error> {
        let base = self.bytes;
        if self.files.len() >= 64
            || visiting.len() >= 32
            || text.len() > MAX_SOURCE_BYTES.saturating_sub(base)
        {
            return Err(error(
                Span::default(),
                "E_LIMIT",
                "module graph exceeds source, file or depth limit",
            ));
        }
        self.bytes = base + text.len() + 1;
        self.files.push((base, path.into(), text));
        let source = &self.files.last().expect("registered source").2;
        let mut tokens = cached.unwrap_or_else(|| lex(source)).map_err(|mut e| {
            e.span.start += base;
            e.span.end += base;
            e
        })?;
        for t in &mut tokens {
            t.span.start += base;
            t.span.end += base;
        }
        let u = parser::parse_unit(tokens, path)?;
        visiting.insert(path.into());
        for i in &u.imports {
            if visiting.contains(&i.path) {
                return Err(error(
                    i.span,
                    "E_MODULE_CYCLE",
                    format!("cyclic module import {}", i.path),
                ));
            }
            if !units.contains_key(&i.path) {
                let contents = match i.path.as_str() {
                    "std::collections" | "std::string" | "std::error" => {
                        format!("module {};", i.path)
                    }
                    "std::core" => include_str!("../../../../std/core.mn").into(),
                    "std::math" => include_str!("../../../../std/math.mn").into(),
                    "std::tensor" => include_str!("../../../../std/tensor.mn").into(),
                    p if p == "std" || p.starts_with("std::") => {
                        return Err(error(i.span, "E_MODULE", "unknown standard module"))
                    }
                    p => read(p).map_err(|s| error(i.span, "E_MODULE", s))?,
                };
                self.load(&i.path, contents, None, units, visiting, read)?;
            }
        }
        visiting.remove(path);
        units.insert(path.into(), u);
        Ok(())
    }
}
pub(super) fn single(tokens: Vec<Token>) -> Result<Program, Error> {
    let u = parser::parse_unit(tokens, "")?;
    if let Some(i) = u.imports.first() {
        return Err(error(i.span, "E_MODULE", "imports require a module loader"));
    }
    link(BTreeMap::from([(String::new(), u)]))
}

#[derive(Clone)]
struct Signature {
    id: String,
    params: Vec<Type>,
    result: Type,
    argument: Option<Type>,
    public: bool,
}
#[derive(Default)]
struct Scope {
    overloads: HashMap<String, Vec<Signature>>,
}
fn link(mut units: BTreeMap<String, Unit>) -> Result<Program, Error> {
    let names = super::nominal::Names::prepare(&mut units)?;
    let mut scopes = BTreeMap::new();
    let mut work = Vec::new();
    for (module, u) in units {
        let mut implemented = BTreeSet::new();
        for c in &u.functions {
            if let Some((owner, method, ty)) = &c.implementation {
                if u.traits.get(owner) != Some(method) {
                    return Err(error(
                        c.f.span,
                        "E_TRAIT",
                        "implementation requires the declared local trait method",
                    ));
                }
                if !implemented.insert((owner.as_str(), scalar(ty))) {
                    return Err(error(
                        c.f.span,
                        "E_COHERENCE",
                        "duplicate trait implementation",
                    ));
                }
            }
        }
        let mut scope = Scope::default();
        let implemented: BTreeSet<_> = implemented
            .into_iter()
            .map(|(n, t)| (n.to_owned(), t))
            .collect();
        for mut c in u.functions {
            if let Some(bound) = &c.bound {
                if !u.traits.contains_key(bound) {
                    return Err(error(c.f.span, "E_TRAIT", "unknown local trait bound"));
                }
                if !["i64", "f64", "bool", "string"]
                    .iter()
                    .any(|t| implemented.contains(&(bound.clone(), Some(*t))))
                {
                    return Err(error(
                        c.f.span,
                        "E_TRAIT",
                        "trait bound has no implementations",
                    ));
                }
                if !implemented.contains(&(bound.clone(), c.argument.as_ref().and_then(scalar))) {
                    continue;
                }
            }
            if work.len() >= 8192 {
                return Err(error(
                    c.f.span,
                    "E_LIMIT",
                    "project specialization limit exceeded",
                ));
            }
            for (_, ty) in &mut c.f.params {
                names.resolve(ty, &module, c.f.span)?;
            }
            names.resolve(&mut c.f.result, &module, c.f.span)?;
            if c.public {
                for t in c.f.params.iter().map(|(_, t)| t).chain([&c.f.result]) {
                    names.check_export(t, c.f.span)?;
                }
            }
            let id = if module.is_empty() && c.argument.is_none() && c.implementation.is_none() {
                c.f.name.clone()
            } else {
                format!("$f{}", work.len())
            };
            scope
                .overloads
                .entry(c.f.name.clone())
                .or_default()
                .push(Signature {
                    id: id.clone(),
                    params: c.f.params.iter().map(|(_, t)| t.clone()).collect(),
                    result: c.f.result.clone(),
                    argument: c.argument,
                    public: c.public,
                });
            c.f.name = id;
            work.push((module.clone(), c.f));
        }
        scopes.insert(module, scope);
    }
    let mut out = Vec::with_capacity(work.len());
    for (module, mut f) in work {
        let mut env: HashMap<String, Type> = f.params.iter().cloned().collect();
        for s in &mut f.body {
            let propagate = matches!(s, Stmt::TryLet(..));
            match s {
                Stmt::Let(name, annotation, e) | Stmt::TryLet(name, annotation, e) => {
                    if let Some(ty) = annotation {
                        names.resolve(ty, &module, e.span)?;
                    }
                    let ty = resolve(e, &module, &scopes, &env, &names, 0)?;
                    env.insert(name.clone(), if propagate { Type::I64 } else { ty });
                }
                Stmt::Each(seq, handler) => {
                    let ty = resolve(seq, &module, &scopes, &env, &names, 0)?;
                    if !matches!(ty, Type::Array(_) | Type::VectorI64) {
                        return Err(error(
                            seq.span,
                            "E_TYPE",
                            "for requires an integer sequence",
                        ));
                    }
                    let (target, member) = names.route(&module, handler, seq.span)?;
                    let candidates = scopes[target]
                        .overloads
                        .get(member)
                        .ok_or_else(|| error(seq.span, "E_NAME", "unknown iteration handler"))?;
                    let mut fits = candidates
                        .iter()
                        .filter(|f| f.params == [Type::I64] && f.result == Type::Unit);
                    let f = fits.next().ok_or_else(|| {
                        error(
                            seq.span,
                            "E_TYPE",
                            "iteration handler must accept i64 and return unit",
                        )
                    })?;
                    if fits.next().is_some() {
                        return Err(error(seq.span, "E_GENERIC", "ambiguous iteration handler"));
                    }
                    if target != module && !f.public {
                        return Err(error(seq.span, "E_PRIVATE", "private iteration handler"));
                    }
                    *handler = f.id.clone();
                }
                Stmt::Print(e) | Stmt::Return(Some(e)) | Stmt::Expr(e) => {
                    resolve(e, &module, &scopes, &env, &names, 0)?;
                }
                Stmt::Return(None) => {}
            }
        }
        out.push(f);
    }
    Ok(out)
}
fn resolve(
    e: &mut Expr,
    module: &str,
    scopes: &BTreeMap<String, Scope>,
    env: &HashMap<String, Type>,
    names: &super::nominal::Names,
    depth: usize,
) -> Result<Type, Error> {
    if depth > 128 {
        return Err(error(e.span, "E_LIMIT", "expression depth exceeded"));
    }
    let nested = |x: &mut Expr| resolve(x, module, scopes, env, names, depth + 1);
    Ok(match &mut e.kind {
        ExprKind::Match(x, arms) => {
            let ty = nested(x)?;
            if names.arms(&ty, [&arms[0].0, &arms[1].0], e.span)? {
                arms.swap(0, 1);
            }
            let Type::Data(layout) = ty else {
                return Err(error(e.span, "E_TYPE", "expected enum"));
            };
            let payload = layout.scalar.ty();
            let mut result = None;
            for (_, handler) in arms {
                let (target, member) = names.route(module, handler, e.span)?;
                let choices = scopes[target]
                    .overloads
                    .get(member)
                    .ok_or_else(|| error(e.span, "E_NAME", "unknown match handler"))?;
                let mut fits = choices
                    .iter()
                    .filter(|s| s.params.as_slice() == std::slice::from_ref(&payload));
                let f = fits
                    .next()
                    .ok_or_else(|| error(e.span, "E_TYPE", "invalid match handler argument"))?;
                if fits.next().is_some() {
                    return Err(error(e.span, "E_GENERIC", "ambiguous match handler"));
                }
                if target != module && !f.public {
                    return Err(error(e.span, "E_PRIVATE", "private match handler"));
                }
                if result.as_ref().is_some_and(|t| *t != f.result) {
                    return Err(error(
                        e.span,
                        "E_TYPE",
                        "match arms must have the same result type",
                    ));
                }
                result = Some(f.result.clone());
                *handler = f.id.clone();
            }
            result.ok_or_else(|| error(e.span, "E_EXHAUSTIVE", "missing arms"))?
        }
        ExprKind::Data(op, layout, x) => op.result(*layout, &nested(x)?, e.span)?,
        ExprKind::Int(_) => Type::I64,
        ExprKind::Float(_) => Type::F64,
        ExprKind::Bool(_) => Type::Bool,
        ExprKind::Str(_) => Type::String,
        ExprKind::Var(n) => env
            .get(n)
            .cloned()
            .ok_or_else(|| error(e.span, "E_NAME", format!("undefined identifier {n}")))?,
        ExprKind::Neg(x) => nested(x)?,
        ExprKind::Cast(t, x) => {
            nested(x)?;
            t.clone()
        }
        ExprKind::Binary(op, l, r) => {
            crate::engine::checker::binary_type(*op, &nested(l)?, &nested(r)?, &e.span)?
        }
        ExprKind::Builtin(op, args) => op.result(
            &args.iter_mut().map(nested).collect::<Result<Vec<_>, _>>()?,
            e.span,
        )?,
        ExprKind::Tensor(rows) => {
            for row in rows.iter_mut() {
                for v in row {
                    nested(v)?;
                }
            }
            Type::Tensor(rows.len(), rows.first().map_or(0, Vec::len))
        }
        ExprKind::Call(name, args) => {
            if let Some(field) = name.strip_prefix('.') {
                let ty = nested(
                    args.first_mut()
                        .ok_or_else(|| error(e.span, "E_TYPE", "missing receiver"))?,
                )?;
                let (owner, key) = names.field(ty.clone(), field, module, e.span)?;
                let sig = scopes[owner].overloads[&key]
                    .iter()
                    .find(|s| s.params == [ty.clone()])
                    .ok_or_else(|| error(e.span, "E_TYPE", "invalid field receiver"))?;
                *name = sig.id.clone();
                return Ok(sig.result.clone());
            }
            let (base, explicit) = name
                .split_once('#')
                .map_or((name.as_str(), None), |(n, t)| (n, Some(t)));
            let (owner, key) = names.route(module, base, e.span)?;
            let scope = &scopes[owner];
            let foreign = owner != module;
            if foreign && explicit.is_none() {
                if let Some(op) = super::Builtin::named(&format!("{owner}::{key}")) {
                    let types = args.iter_mut().map(nested).collect::<Result<Vec<_>, _>>()?;
                    let ty = op.result(&types, e.span)?;
                    e.kind = ExprKind::Builtin(op, std::mem::take(args));
                    return Ok(ty);
                }
            }
            let candidates = scope
                .overloads
                .get(key)
                .ok_or_else(|| error(e.span, "E_NAME", format!("undefined function {base}")))?;
            if foreign && !candidates[0].public {
                return Err(error(
                    e.span,
                    "E_PRIVATE",
                    format!("private function {base}"),
                ));
            }
            let types = args.iter_mut().map(nested).collect::<Result<Vec<_>, _>>()?;
            let mut suitable = candidates.iter().filter(|c| {
                c.params == types
                    && explicit.is_none_or(|t| c.argument.as_ref().and_then(scalar) == Some(t))
            });
            let c = suitable.next().ok_or_else(|| {
                error(
                    e.span,
                    "E_ARGUMENTS",
                    format!("no matching signature for {base} with {types:?}"),
                )
            })?;
            if suitable.next().is_some() {
                return Err(error(
                    e.span,
                    "E_GENERIC",
                    "ambiguous call; supply an explicit type argument",
                ));
            }
            *name = c.id.clone();
            c.result.clone()
        }
    })
}
#[cfg(test)]
mod timings {
    use super::*;
    use std::{hint::black_box, time::Instant};
    #[test]
    #[ignore = "isolated stage measurements; run in release mode"]
    fn phase13_stage_samples() {
        let root = "import math;fn main(){print(math::square(7));}";
        let lib = include_str!("../../../../std/math.mn").replacen(
            "module std::math;",
            "module math;",
            1,
        );
        let lexed = lex(&lib).unwrap();
        let entry = lex(root).unwrap();
        for i in 0..35 {
            let tokens = lexed.clone();
            let t = Instant::now();
            let u = parser::parse_unit(tokens, "math").unwrap();
            let specialize = t.elapsed().as_nanos();
            let graph = BTreeMap::from([
                (
                    String::new(),
                    parser::parse_unit(entry.clone(), "").unwrap(),
                ),
                ("math".into(), u),
            ]);
            let t = Instant::now();
            let ast = link(graph).unwrap();
            let resolve = t.elapsed().as_nanos();
            let t = Instant::now();
            black_box(crate::engine::validate(&ast).unwrap());
            let check = t.elapsed().as_nanos();
            let t = Instant::now();
            let mut src = Sources::default();
            black_box(src.parse(root.into(), |_| Ok(lib.clone())).unwrap());
            let total = t.elapsed().as_nanos();
            println!("PH13 {i} {specialize} {resolve} {check} {total}");
        }
    }
}
