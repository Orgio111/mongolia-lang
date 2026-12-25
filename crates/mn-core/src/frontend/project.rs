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
    pub arguments: Option<Vec<Type>>,
    pub bounds: Vec<Option<String>>,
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
        let (base, path, text) = self.files.get(i)?;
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
        let source = &self
            .files
            .last()
            .ok_or_else(|| Error {
                span: Span::default(),
                code: "E_INTERNAL",
                detail: "source registration failed".into(),
            })?
            .2;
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
                    "std::collections" | "std::string" | "std::error" | "std::hardware"
                    | "std::io" | "std::process" | "std::bits" | "std::mem" | "std::simd"
                    | "std::json" | "std::ai" | "std::ad" => {
                        format!("module {};", i.path)
                    }
                    "std::core" => include_str!("../../../../std/core.mn").into(),
                    "std::math" => include_str!("../../../../std/math.mn").into(),
                    "std::nn" => include_str!("../../../../std/nn.mn").into(),
                    "std::tensor" => include_str!("../../../../std/tensor.mn").into(),
                    "std::fs" => include_str!("../../../../std/fs.mn").into(),
                    "std::time" => include_str!("../../../../std/time.mn").into(),
                    "std::random" => include_str!("../../../../std/random.mn").into(),
                    "std::device" => include_str!("../../../../std/device.mn").into(),
                    "std::serialization" => include_str!("../../../../std/serialization.mn").into(),
                    "std::sync" => include_str!("../../../../std/sync.mn").into(),
                    "std::net" => include_str!("../../../../std/net.mn").into(),
                    "std::ai::byte" => include_str!("../../../../std/ai/byte.mn").into(),
                    "std::ai::reflex" => include_str!("../../../../std/ai/reflex.mn").into(),
                    "std::ai::bitlm" => include_str!("../../../../std/ai/bitlm.mn").into(),
                    "std::ai::bitlinear" => include_str!("../../../../std/ai/bitlinear.mn").into(),
                    "std::ai::adapter" => include_str!("../../../../std/ai/adapter.mn").into(),
                    "std::ai::distill" => include_str!("../../../../std/ai/distill.mn").into(),
                    "std::ai::global" => include_str!("../../../../std/ai/global.mn").into(),
                    "std::ai::patcher" => include_str!("../../../../std/ai/patcher.mn").into(),
                    "std::ai::router" => include_str!("../../../../std/ai/router.mn").into(),
                    "std::ai::memory" => include_str!("../../../../std/ai/memory.mn").into(),
                    "std::ai::compiler" => include_str!("../../../../std/ai/compiler.mn").into(),
                    "std::ai::structured" => {
                        include_str!("../../../../std/ai/structured.mn").into()
                    }
                    "std::ai::baml" => include_str!("../../../../std/ai/structured.mn").replacen(
                        "module std::ai::structured;",
                        "module std::ai::baml;",
                        1,
                    ),
                    "std::ai::transformer" => {
                        include_str!("../../../../std/ai/transformer.mn").into()
                    }
                    "std::ai::lora" => include_str!("../../../../std/ai/lora.mn").into(),
                    "std::ai::bitnet" => include_str!("../../../../std/ai/bitnet.mn").into(),
                    "std::ai::kv_cache" => include_str!("../../../../std/ai/kv_cache.mn").into(),
                    "std::crypto" => include_str!("../../../../std/crypto.mn").into(),
                    "std::collections::ring" => {
                        include_str!("../../../../std/collections_ring.mn").into()
                    }
                    "std::utf8" => include_str!("../../../../std/utf8.mn").into(),
                    "std::path" => include_str!("../../../../std/path.mn").into(),
                    "std::thread" => include_str!("../../../../std/thread.mn").into(),
                    "std::channel" => include_str!("../../../../std/channel.mn").into(),
                    "std::test" => include_str!("../../../../std/test.mn").into(),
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
    arguments: Option<Vec<Type>>,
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
        'candidate: for mut c in u.functions {
            for (index, bound) in c.bounds.iter().enumerate() {
                let Some(bound) = bound else {
                    continue;
                };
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
                let argument = c
                    .arguments
                    .as_ref()
                    .and_then(|arguments| arguments.get(index))
                    .and_then(scalar);
                if !implemented.contains(&(bound.clone(), argument)) {
                    continue 'candidate;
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
            let id = if module.is_empty() && c.arguments.is_none() && c.implementation.is_none() {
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
                    arguments: c.arguments,
                    public: c.public,
                });
            c.f.name = id;
            work.push((module.clone(), c.f));
        }
        scopes.insert(module, scope);
    }
    let mut out = Vec::with_capacity(work.len());
    for (module, mut f) in work {
        let env: HashMap<String, Type> = f.params.iter().cloned().collect();
        resolve_statements(&mut f.body, &module, &scopes, &env, &names, 0)?;
        out.push(f);
    }
    Ok(out)
}

fn resolve_statements(
    statements: &mut [Stmt],
    module: &str,
    scopes: &BTreeMap<String, Scope>,
    env: &HashMap<String, Type>,
    names: &super::nominal::Names,
    depth: usize,
) -> Result<(), Error> {
    if depth > 128 {
        return Err(error(
            Span::default(),
            "E_LIMIT",
            "block nesting exceeds 128",
        ));
    }
    let mut local = env.clone();
    for statement in statements {
        match statement {
            Stmt::Let(name, annotation, e)
            | Stmt::TryLet(name, annotation, e)
            | Stmt::MutLet(name, annotation, e) => {
                if let Some(ty) = annotation {
                    names.resolve(ty, module, e.span)?;
                }
                let ty = resolve(e, module, scopes, &local, names, 0)?;
                local.insert(
                    name.clone(),
                    if matches!(statement, Stmt::TryLet(..)) {
                        Type::I64
                    } else {
                        ty
                    },
                );
            }
            Stmt::PlacedLet { name, ty, expr, .. } => {
                if let Some(ann) = ty {
                    names.resolve(ann, module, expr.span)?;
                }
                let inferred = resolve(expr, module, scopes, &local, names, 0)?;
                local.insert(name.clone(), inferred);
            }
            Stmt::Assign(_, e, _) => {
                resolve(e, module, scopes, &local, names, 0)?;
            }
            Stmt::Each(seq, handler) => {
                let ty = resolve(seq, module, scopes, &local, names, 0)?;
                if !matches!(ty, Type::Array(_) | Type::VectorI64) {
                    return Err(error(
                        seq.span,
                        "E_TYPE",
                        "for requires an integer sequence",
                    ));
                }
                let (target, member) = names.route(module, handler, seq.span)?;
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
            Stmt::If {
                condition,
                then_body,
                else_body,
                ..
            } => {
                resolve(condition, module, scopes, &local, names, 0)?;
                resolve_statements(then_body, module, scopes, &local, names, depth + 1)?;
                if let Some(body) = else_body {
                    resolve_statements(body, module, scopes, &local, names, depth + 1)?;
                }
            }
            Stmt::For {
                binder,
                sequence,
                body,
                ..
            } => {
                let ty = resolve(sequence, module, scopes, &local, names, 0)?;
                if !matches!(ty, Type::Array(_) | Type::VectorI64) {
                    return Err(error(
                        sequence.span,
                        "E_TYPE",
                        "for requires an integer sequence",
                    ));
                }
                let mut loop_env = local.clone();
                loop_env.insert(binder.clone(), Type::I64);
                resolve_statements(body, module, scopes, &loop_env, names, depth + 1)?;
            }
            Stmt::While {
                condition, body, ..
            } => {
                resolve(condition, module, scopes, &local, names, 0)?;
                resolve_statements(body, module, scopes, &local, names, depth + 1)?;
            }
            Stmt::Print(e) | Stmt::Return(Some(e)) | Stmt::Expr(e) => {
                resolve(e, module, scopes, &local, names, 0)?;
            }
            Stmt::Spawn { body, .. } => {
                resolve_statements(body, module, scopes, &local, names, depth + 1)?;
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(Option::None) => {}
        }
    }
    Ok(())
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
        ExprKind::MatchValue(scrutinee, arms) => {
            let st = resolve(scrutinee, module, scopes, env, names, depth + 1)?;
            let mut result_ty: Option<Type> = None;
            for arm in arms {
                let mut inner = env.clone();
                match &arm.pattern {
                    super::ValuePattern::Some(name) | super::ValuePattern::Ok(name) => {
                        inner.insert(name.clone(), Type::I64);
                    }
                    super::ValuePattern::Err(name) => {
                        inner.insert(name.clone(), Type::I64);
                    }
                    super::ValuePattern::None => {}
                }
                let t = resolve(&mut arm.body, module, scopes, &inner, names, depth + 1)?;
                result_ty = Some(t);
            }
            let _ = st;
            result_ty.ok_or_else(|| error(e.span, "E_EXHAUSTIVE", "missing arms"))?
        }
        ExprKind::MatchBits(scrutinee, arms) => {
            let _ = resolve(scrutinee, module, scopes, env, names, depth + 1)?;
            let mut result_ty: Option<Type> = None;
            for arm in arms {
                let mut inner = env.clone();
                if let Some(segs) = &arm.segments {
                    for seg in segs {
                        match seg {
                            super::BitSegment::Bind { name, .. } => {
                                inner.insert(name.clone(), Type::I64);
                            }
                            super::BitSegment::TailBytes { name } => {
                                inner.insert(name.clone(), Type::VectorU8);
                            }
                            super::BitSegment::Literal { .. } => {}
                        }
                    }
                }
                let t = resolve(&mut arm.body, module, scopes, &inner, names, depth + 1)?;
                result_ty = Some(t);
            }
            result_ty.ok_or_else(|| error(e.span, "E_EXHAUSTIVE", "missing arms"))?
        }
        ExprKind::Data(op, layout, args) => {
            let types = args.iter_mut().map(nested).collect::<Result<Vec<_>, _>>()?;
            op.result(*layout, &types, e.span)?
        }
        ExprKind::Int(_) => Type::I64,
        ExprKind::Float(_) => Type::F64,
        ExprKind::Bool(_) => Type::Bool,
        ExprKind::Str(_) => Type::String,
        ExprKind::Var(n) => env
            .get(n)
            .cloned()
            .ok_or_else(|| error(e.span, "E_NAME", format!("undefined identifier {n}")))?,
        ExprKind::Move(x) => nested(x)?,
        ExprKind::Neg(x) => nested(x)?,
        ExprKind::Not(x) => {
            let ty = nested(x)?;
            if ty != Type::Bool {
                return Err(error(e.span, "E_TYPE", "expected bool"));
            }
            Type::Bool
        }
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
            let ad = super::AdMode::split(name);
            let target_name = ad.map_or(name.as_str(), |(_, target)| target);
            let (base, explicit) = if let Some((base, encoded)) = target_name.split_once('#') {
                let arguments = encoded
                    .split(',')
                    .map(|name| match name {
                        "i64" => Some(Type::I64),
                        "f64" => Some(Type::F64),
                        "bool" => Some(Type::Bool),
                        "string" => Some(Type::String),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| error(e.span, "E_GENERIC", "invalid generic type argument"))?;
                (base, Some(arguments))
            } else {
                (target_name, None)
            };
            let (owner, key) = names.route(module, base, e.span)?;
            let scope = &scopes[owner];
            let foreign = owner != module;
            if ad.is_none() && foreign && explicit.is_none() {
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
            let primal_types = if let Some((mode, _)) = ad {
                let expected = if mode == super::AdMode::Grad { 1 } else { 2 };
                if types.len() != expected {
                    return Err(error(
                        e.span,
                        "E_ARGUMENTS",
                        format!(
                            "derivative expects {expected} arguments, found {}",
                            types.len()
                        ),
                    ));
                }
                if candidates.iter().all(|c| c.params.len() != 1) {
                    return Err(error(e.span, "E_AD", "AD requires a unary function"));
                }
                if let [candidate] = candidates.as_slice() {
                    if let [input] = candidate.params.as_slice() {
                        if input != &types[0] {
                            return Err(error(
                                args[0].span,
                                "E_TYPE",
                                format!("expected {input:?}, found {:?}", types[0]),
                            ));
                        }
                    }
                }
                &types[..1]
            } else {
                &types[..]
            };
            let mut suitable = candidates.iter().filter(|c| {
                c.params == primal_types
                    && explicit
                        .as_ref()
                        .is_none_or(|arguments| c.arguments.as_ref() == Some(arguments))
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
            if let Some((mode, _)) = ad {
                let (expected, result) = mode.signature(&c.params[0], &c.result, e.span)?;
                if let Some(index) = expected.iter().zip(&types).position(|(a, b)| a != b) {
                    return Err(error(
                        args[index].span,
                        "E_TYPE",
                        format!("expected {:?}, found {:?}", expected[index], types[index]),
                    ));
                }
                *name = mode.marker(&c.id);
                result
            } else {
                *name = c.id.clone();
                c.result.clone()
            }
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

#[cfg(test)]
mod derivative_resolution {
    use super::*;

    fn calls(source: &str, lib: &str) -> Result<Vec<String>, Error> {
        let mut sources = Sources::default();
        let program = sources.parse(source.into(), |_| Ok(lib.into()))?;
        let main = program
            .iter()
            .find(|f| f.name == "main")
            .ok_or_else(|| Error {
                span: Span::default(),
                code: "E_INTERNAL",
                detail: "main function missing from parsed program".into(),
            })?;
        main.body
            .iter()
            .map(|s| match s {
                Stmt::Print(Expr {
                    kind: ExprKind::Call(name, _),
                    ..
                }) => Ok(name.clone()),
                _ => Err(Error {
                    span: Span::default(),
                    code: "E_INTERNAL",
                    detail: "expected a call inside print".into(),
                }),
            })
            .collect()
    }

    #[test]
    fn bilingual_ad_uses_one_resolved_target_and_the_complete_span() {
        let src = "функц main(){хэвлэх(уламжлал(алдагдал)(3.0)); хэвлэх(jvp(алдагдал)(3.0,2.0)); хэвлэх(хосшүргэгч(алдагдал)(3.0,2.0));}";
        let names = calls(src, "").unwrap();
        assert_eq!(
            names,
            ["$ad:grad:алдагдал", "$ad:jvp:алдагдал", "$ad:vjp:алдагдал"]
        );
        let p = parser::parse(src).unwrap();
        let expr = match p.first().and_then(|function| function.body.first()) {
            Some(Stmt::Print(expr)) => expr,
            _ => panic!("expected print statement"),
        };
        assert_eq!(
            src.get(expr.span.start..expr.span.end),
            Some("уламжлал(алдагдал)(3.0)")
        );
    }

    #[test]
    fn ordinary_jvp_identifiers_keep_their_meanings() {
        let src = "fn jvp(x:i64)->i64{return x;} fn шүргэгч(x:i64)->i64{return x;} fn main(){print(jvp(1));print(шүргэгч(2));}";
        assert_eq!(calls(src, "").unwrap(), ["jvp", "шүргэгч"]);
    }

    #[test]
    fn module_alias_resolves_same_generic_specialization() {
        let src = "import algebra as a;fn main(){print(grad(a::id)(2.0));print(уламжлал(a::id<f64>)(2.0));}";
        let names = calls(src, "module algebra; pub fn id<T>(x:T)->T{return x;}").unwrap();
        assert_eq!(names[0], names[1]);
        assert!(names[0].starts_with("$ad:grad:$f"));
    }

    #[test]
    fn private_named_target_and_seed_disagreement_are_checked() {
        let src = "import lib; fn main(){print(vjp(lib::loss)(1.0, [[2.0]]));}";
        let lib = "module lib; fn loss(x:f64)->f64{return x;}";
        assert_eq!(calls(src, lib).unwrap_err().code, "E_PRIVATE");
        let public_lib = lib.replace("fn", "pub fn");
        let e = calls(src, public_lib.as_str()).unwrap_err();
        assert_eq!(e.code, "E_TYPE");
        assert_eq!(src.get(e.span.start..e.span.end), Some("[[2.0]]"));
    }

    #[test]
    fn malformed_derivative_targets_are_diagnosed() {
        for expr in ["grad(f)", "grad(f+f)(3.0)", "vjp(f,f)(1.0,2.0)", "grad"] {
            assert_eq!(
                parser::parse(&format!("fn main(){{print({expr});}}"))
                    .unwrap_err()
                    .code,
                "E_AD"
            );
        }
    }
}
