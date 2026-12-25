use super::*;
use crate::frontend::project::{scalar, Candidate, Import, Unit};
use std::collections::BTreeSet;

impl Parser {
    fn path(&mut self) -> Result<String, Error> {
        let mut path = self.ident()?;
        while self.symbol(':') {
            self.expect(':')?;
            path.push_str("::");
            if path == "std::" && self.word("string") {
                path.push_str("string");
            } else {
                path.push_str(&self.ident()?);
            }
        }
        if path.len() > 256 {
            return Err(self.fail("module path exceeds 256 bytes"));
        }
        Ok(path)
    }
    fn generic(
        &mut self,
        unit: &mut Unit,
        name: String,
        public: bool,
        start: usize,
    ) -> Result<(), Error> {
        let mut parameters = Vec::new();
        let mut bounds = Vec::new();
        loop {
            let parameter = self.ident()?;
            if parameter.len() > 256 || name.len() > 256 {
                return Err(self.fail("generic identifier exceeds 256 bytes"));
            }
            if parameters.iter().any(|seen| seen == &parameter) {
                return Err(error(
                    self.current().span,
                    "E_DUPLICATE",
                    "duplicate generic parameter",
                ));
            }
            parameters.push(parameter);
            bounds.push(if self.symbol(':') {
                Some(self.ident()?)
            } else {
                None
            });
            if self.symbol('>') {
                break;
            }
            self.expect(',')?;
            if parameters.len() >= crate::frontend::MAX_GENERIC_PARAMETERS {
                return Err(error(
                    self.current().span,
                    "E_LIMIT",
                    "generic parameter limit exceeded",
                ));
            }
        }
        let combinations = [Type::I64, Type::F64, Type::Bool, Type::String]
            .len()
            .pow(parameters.len() as u32);
        if unit
            .functions
            .len()
            .checked_add(combinations)
            .is_none_or(|count| count > 4096)
        {
            return Err(error(
                self.current().span,
                "E_LIMIT",
                "module specialization limit exceeded",
            ));
        }
        let domain = [Type::I64, Type::F64, Type::Bool, Type::String];
        let head = self.pos;
        for first in &domain {
            if parameters.len() == 1 {
                self.pos = head;
                self.substitution = Some(parameters.iter().cloned().zip([first.clone()]).collect());
                let f = self.body(start, name.clone())?;
                unit.functions.push(Candidate {
                    f,
                    public,
                    arguments: Some(
                        parameters
                            .iter()
                            .cloned()
                            .zip([first.clone()])
                            .map(|(_, ty)| ty)
                            .collect(),
                    ),
                    bounds: bounds.clone(),
                    implementation: None,
                });
            } else {
                for second in &domain {
                    self.pos = head;
                    let selected = vec![first.clone(), second.clone()];
                    self.substitution = Some(
                        parameters
                            .iter()
                            .cloned()
                            .zip(selected.iter().cloned())
                            .collect(),
                    );
                    let f = self.body(start, name.clone())?;
                    unit.functions.push(Candidate {
                        f,
                        public,
                        arguments: Some(selected),
                        bounds: bounds.clone(),
                        implementation: None,
                    });
                }
            }
        }
        self.substitution = None;
        Ok(())
    }
}
pub(in crate::frontend) fn parse_unit(tokens: Vec<Token>, path: &str) -> Result<Unit, Error> {
    let mut p = Parser {
        tokens,
        pos: 0,
        depth: 0,
        nodes: 0,
        substitution: None,
        comptime: crate::frontend::ComptimeEnv::default(),
        local_shadow: Vec::new(),
    };
    let mut u = Unit::default();
    if p.word("module") || p.word("модуль") {
        let declared = p.path()?;
        if declared != path && !(path.is_empty() && matches!(declared.as_str(), "main" | "lib")) {
            return Err(p.fail("module declaration does not match its path"));
        }
        p.expect(';')?;
    }
    let mut aliases = BTreeSet::new();
    let mut paths = BTreeSet::new();
    loop {
        let public = p.current().kind == TokenKind::Word("pub".into())
            && p.tokens
                .get(p.pos + 1)
                .is_some_and(|t| t.kind == TokenKind::Word("import".into()));
        if public {
            p.bump();
        }
        if !p.word("import") {
            break;
        }
        let span = p.tokens[p.pos - 1].span;
        if let TokenKind::Str(spec) = p.current().kind.clone() {
            p.bump();
            let Some((target, module)) = spec.split_once(':') else {
                return Err(error(
                    span,
                    "E_FFI",
                    format!("foreign import \"{spec}\" must start with py:, rust:, or c:"),
                ));
            };
            if !matches!(target, "py" | "rust" | "c") || module.is_empty() {
                return Err(error(
                    span,
                    "E_FFI",
                    format!("unsupported foreign import target \"{spec}\""),
                ));
            }
            if p.word("as") || p.word("гэж") {
                let _ = p.ident()?;
            }
            p.expect(';')?;
            continue;
        }
        let path = p.path()?;
        let alias = if p.word("as") || p.word("гэж") {
            p.ident()?
        } else if path == "std::io" {
            return Err(error(
                span,
                "E_MODULE",
                "std::io requires an explicit import alias",
            ));
        } else {
            path.rsplit("::").next().unwrap_or(&path).into()
        };
        p.expect(';')?;
        if !aliases.insert(alias.clone()) || !paths.insert(path.clone()) {
            return Err(error(span, "E_DUPLICATE", "duplicate import"));
        }
        u.imports.push(Import {
            path,
            alias,
            span,
            public,
        });
    }
    let mut names = BTreeSet::new();
    while p.current().kind != TokenKind::Eof {
        let span = p.current().span;
        if u.functions.len() >= 4096 {
            return Err(error(
                span,
                "E_LIMIT",
                "module specialization limit exceeded",
            ));
        }
        if p.word("comptime") {
            if p.word("let") {
                let name = p.ident()?;
                if p.symbol(':') {
                    let _ = p.ty()?;
                }
                p.expect('=')?;
                let expr = p.expr(0)?;
                p.expect(';')?;
                let val = p.comptime.eval_expr(&expr)?;
                p.comptime.vars.insert(name, val);
                continue;
            }
            let mut f = p.function()?;
            f.meta.is_comptime = true;
            if !names.insert(f.name.clone()) {
                return Err(error(
                    span,
                    "E_DUPLICATE",
                    format!("duplicate function {}", f.name),
                ));
            }
            p.comptime.fns.insert(f.name.clone(), f.clone());
            u.functions.push(Candidate {
                f,
                public: false,
                arguments: None,
                bounds: Vec::new(),
                implementation: None,
            });
            continue;
        }
        let (ad_attr, kernel_tile) = p.parse_item_decorators()?;
        let public = p.word("pub");
        if p.current().kind == TokenKind::Word("extern".into()) {
            let mut f = p.parse_extern_fn()?;
            f.meta.ad_attr = ad_attr;
            f.meta.kernel_tile = kernel_tile;
            if !names.insert(f.name.clone()) {
                return Err(error(
                    span,
                    "E_DUPLICATE",
                    format!("duplicate function {}", f.name),
                ));
            }
            u.functions.push(Candidate {
                f,
                public: true,
                arguments: None,
                bounds: Vec::new(),
                implementation: None,
            });
            continue;
        }
        if p.word("kernel") {
            let _ = p.word("fn");
            let name = p.ident()?;
            if !names.insert(name.clone()) {
                return Err(error(
                    span,
                    "E_DUPLICATE",
                    format!("duplicate function {name}"),
                ));
            }
            let mut f = p.body(span.start, name)?;
            f.meta.ad_attr = ad_attr;
            f.meta.kernel_tile = Some(kernel_tile.unwrap_or((16, 16)));
            u.functions.push(Candidate {
                f,
                public,
                arguments: None,
                bounds: Vec::new(),
                implementation: None,
            });
            continue;
        }
        if p.word("fn") {
            let name = p.ident()?;
            if !names.insert(name.clone()) {
                return Err(error(
                    span,
                    "E_DUPLICATE",
                    format!("duplicate function {name}"),
                ));
            }
            if p.symbol('<') {
                if name == "main" && path.is_empty() {
                    return Err(error(span, "E_MAIN", "main cannot be generic"));
                }
                p.generic(&mut u, name, public, span.start)?;
            } else {
                let mut f = p.body(span.start, name)?;
                f.meta.ad_attr = ad_attr;
                f.meta.kernel_tile = kernel_tile;
                u.functions.push(Candidate {
                    f,
                    public,
                    arguments: None,
                    bounds: Vec::new(),
                    implementation: None,
                });
            }
        } else if matches!(&p.current().kind,TokenKind::Word(s) if s=="struct"||s=="enum") {
            let sum = matches!(p.bump().kind,TokenKind::Word(s) if s=="enum");
            let name = p.ident()?;
            if name.len() > 256
                || !names.insert(name.clone())
                || aliases.contains(&name)
                || matches!(
                    name.as_str(),
                    "Vec" | "Array" | "Map" | "Set" | "Option" | "Result"
                )
            {
                return Err(error(span, "E_DUPLICATE", "nominal type name collision"));
            }
            p.expect('<')?;
            let binder = p.ident()?;
            p.expect('>')?;
            p.expect('{')?;
            let mut members = Vec::new();
            if sum {
                for idx in 0..2 {
                    if idx != 0 {
                        p.expect(',')?;
                    }
                    let member = p.ident()?;
                    if member.len() > 256
                        || members.contains(&member)
                        || matches!(member.as_str(), "payload" | "tag")
                    {
                        return Err(error(span, "E_DUPLICATE", "nominal member name collision"));
                    }
                    p.expect('(')?;
                    if !p.word(&binder) {
                        return Err(p.fail("expected scalar type parameter"));
                    }
                    p.expect(')')?;
                    members.push(member);
                }
                p.symbol(',');
                p.expect('}')?;
            } else {
                if p.symbol('}') {
                    return Err(p.fail("record must declare at least one field"));
                }
                loop {
                    let member = p.ident()?;
                    if member.len() > 256 || members.contains(&member) || member == "new" {
                        return Err(error(span, "E_DUPLICATE", "nominal member name collision"));
                    }
                    if members.len() >= crate::frontend::MAX_NOMINAL_FIELDS {
                        return Err(error(span, "E_LIMIT", "nominal field limit exceeded"));
                    }
                    p.expect(':')?;
                    if !p.word(&binder) {
                        return Err(p.fail("expected scalar type parameter"));
                    }
                    members.push(member);
                    if p.symbol('}') {
                        break;
                    }
                    p.expect(',')?;
                    if p.symbol('}') {
                        break;
                    }
                }
            }
            u.declarations.push(crate::frontend::nominal::Declaration {
                name,
                public,
                span: Span {
                    start: span.start,
                    end: p.tokens[p.pos - 1].span.end,
                },
                members,
                sum,
            });
        } else if !public && p.word("trait") {
            let name = p.ident()?;
            if !names.insert(name.clone()) || aliases.contains(&name) {
                return Err(error(span, "E_DUPLICATE", "trait name collision"));
            }
            p.expect('{')?;
            if !p.word("fn") {
                return Err(p.fail("expected a required method"));
            }
            let method = p.ident()?;
            p.expect('(')?;
            p.ident()?;
            p.expect(':')?;
            if !(p.word("Self") || p.word("Өөрөө")) {
                return Err(p.fail("expected Self"));
            }
            p.expect(')')?;
            if p.bump().kind != TokenKind::Arrow || !(p.word("Self") || p.word("Өөрөө")) {
                return Err(p.fail("expected -> Self"));
            }
            p.expect(';')?;
            p.expect('}')?;
            u.traits.insert(name, method);
        } else if !public && p.word("impl") {
            let owner = p.ident()?;
            if !p.word("for") {
                return Err(p.fail("expected for"));
            }
            let ty = p.ty()?;
            if scalar(&ty).is_none() {
                return Err(p.fail("expected a scalar receiver"));
            }
            p.expect('{')?;
            let mut f = p.function()?;
            if f.params.len() != 1 || f.params[0].1 != ty || f.result != ty {
                return Err(error(
                    span,
                    "E_TRAIT",
                    "implementation must have signature (Self) -> Self",
                ));
            }
            p.expect('}')?;
            let method = f.name.clone();
            f.name = format!("{owner}::{method}");
            u.functions.push(Candidate {
                f,
                public: false,
                arguments: None,
                bounds: Vec::new(),
                implementation: Some((owner, method, ty)),
            });
        } else {
            return Err(p.fail("expected function, trait or implementation"));
        }
    }
    Ok(u)
}
