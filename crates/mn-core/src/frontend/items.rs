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
        let parameter = self.ident()?;
        if parameter.len() > 256 || name.len() > 256 {
            return Err(self.fail("generic identifier exceeds 256 bytes"));
        }
        let bound = if self.symbol(':') {
            Some(self.ident()?)
        } else {
            None
        };
        self.expect('>')?;
        let head = self.pos;
        for ty in [Type::I64, Type::F64, Type::Bool, Type::String] {
            self.pos = head;
            self.substitution = Some((parameter.clone(), ty.clone()));
            let f = self.body(start, name.clone())?;
            unit.functions.push(Candidate {
                f,
                public,
                argument: Some(ty),
                bound: bound.clone(),
                implementation: None,
            });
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
        let path = p.path()?;
        let alias = if p.word("as") || p.word("гэж") {
            p.ident()?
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
        let public = p.word("pub");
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
                let f = p.body(span.start, name)?;
                u.functions.push(Candidate {
                    f,
                    public,
                    argument: None,
                    bound: None,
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
            for idx in 0..if sum { 2 } else { 1 } {
                if idx != 0 {
                    p.expect(',')?;
                }
                let member = p.ident()?;
                if member.len() > 256
                    || members.contains(&member)
                    || (sum && matches!(member.as_str(), "payload" | "tag"))
                    || (!sum && member == "new")
                {
                    return Err(error(span, "E_DUPLICATE", "nominal member name collision"));
                }
                p.expect(if sum { '(' } else { ':' })?;
                if !p.word(&binder) {
                    return Err(p.fail("expected scalar type parameter"));
                }
                if sum {
                    p.expect(')')?;
                }
                members.push(member);
            }
            p.symbol(',');
            p.expect('}')?;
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
                argument: None,
                bound: None,
                implementation: Some((owner, method, ty)),
            });
        } else {
            return Err(p.fail("expected function, trait or implementation"));
        }
    }
    Ok(u)
}
