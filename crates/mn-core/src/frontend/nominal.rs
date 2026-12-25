use super::project::{Candidate, Unit};
use super::{error, DataOp, DataType, Error, Expr, ExprKind, Function, Scalar, Span, Stmt, Type};
use std::collections::BTreeMap;
pub(super) struct Declaration {
    pub name: String,
    pub public: bool,
    pub span: Span,
    pub members: Vec<String>,
    pub sum: bool,
}
pub(super) struct Names {
    imports: BTreeMap<String, BTreeMap<String, (String, bool)>>,
    variants: Vec<Vec<String>>,
    types: BTreeMap<(String, String), (u16, bool, bool)>,
    fields: Vec<(String, String, Vec<String>, bool)>,
}
impl Names {
    pub fn prepare(units: &mut BTreeMap<String, Unit>) -> Result<Self, Error> {
        let mut names = Self {
            imports: units
                .iter()
                .map(|(m, u)| {
                    (
                        m.clone(),
                        u.imports
                            .iter()
                            .map(|i| (i.alias.clone(), (i.path.clone(), i.public)))
                            .collect(),
                    )
                })
                .collect(),
            variants: Vec::new(),
            types: BTreeMap::new(),
            fields: Vec::new(),
        };
        for (module, unit) in units.iter_mut() {
            for d in &unit.declarations {
                let operations = if d.sum {
                    vec![
                        (d.members[0].clone(), DataOp::First),
                        (d.members[1].clone(), DataOp::Second),
                        ("tag".into(), DataOp::Tag),
                        ("payload".into(), DataOp::Payload),
                    ]
                } else {
                    let mut operations = vec![("new".into(), DataOp::Record)];
                    operations.extend(d.members.iter().enumerate().map(|(index, member)| {
                        let op = if d.members.len() == 1 {
                            DataOp::Payload
                        } else {
                            DataOp::Field(index as u8)
                        };
                        (member.clone(), op)
                    }));
                    operations
                };
                let generated = operations
                    .len()
                    .checked_mul(Scalar::ALL.len())
                    .and_then(|n| unit.functions.len().checked_add(n))
                    .ok_or_else(|| {
                        error(d.span, "E_LIMIT", "module specialization limit exceeded")
                    })?;
                if generated > 4096 {
                    return Err(error(
                        d.span,
                        "E_LIMIT",
                        "module specialization limit exceeded",
                    ));
                }
                let id = u16::try_from(names.fields.len())
                    .map_err(|_| error(d.span, "E_LIMIT", "too many nominal declarations"))?;
                names
                    .types
                    .insert((module.clone(), d.name.clone()), (id, d.sum, d.public));
                names.variants.push(d.members.clone());
                names
                    .fields
                    .push((module.clone(), d.name.clone(), d.members.clone(), d.public));
                for (method, op) in operations {
                    for scalar in Scalar::ALL {
                        let layout = DataType {
                            declaration: id,
                            scalar,
                            sum: d.sum,
                            fields: if d.sum { 1 } else { d.members.len() as u8 },
                        };
                        let params = if matches!(op, DataOp::Record) {
                            d.members
                                .iter()
                                .enumerate()
                                .map(|(index, _)| (format!("$value{index}"), scalar.ty()))
                                .collect::<Vec<_>>()
                        } else if matches!(op, DataOp::Payload | DataOp::Tag | DataOp::Field(_)) {
                            vec![("$value".into(), Type::Data(layout))]
                        } else {
                            vec![("$value".into(), scalar.ty())]
                        };
                        let args = if matches!(op, DataOp::Record) {
                            params
                                .iter()
                                .map(|(name, _)| Expr {
                                    span: d.span,
                                    kind: ExprKind::Var(name.clone()),
                                })
                                .collect()
                        } else {
                            vec![Expr {
                                span: d.span,
                                kind: ExprKind::Var("$value".into()),
                            }]
                        };
                        let param_types =
                            params.iter().map(|(_, ty)| ty.clone()).collect::<Vec<_>>();
                        let result = op.result(layout, &param_types, d.span)?;
                        let body = Expr {
                            span: d.span,
                            kind: ExprKind::Data(op, layout, args),
                        };
                        unit.functions.push(Candidate {
                            f: Function {
                                name: format!("{}::{method}", d.name),
                                params,
                                result,
                                span: d.span,
                                body: vec![Stmt::Return(Some(body))],
                                meta: Default::default(),
                            },
                            public: d.public,
                            arguments: Some(vec![scalar.ty()]),
                            bounds: Vec::new(),
                            implementation: None,
                        });
                    }
                }
            }
        }
        Ok(names)
    }
    pub fn route<'a, 'p>(
        &'a self,
        from: &'a str,
        path: &'p str,
        span: Span,
    ) -> Result<(&'a str, &'p str), Error> {
        let mut owner = from;
        let mut rest = path;
        while let Some((prefix, tail)) = rest.split_once("::") {
            let Some((target, public)) = self.imports[owner].get(prefix) else {
                break;
            };
            if owner != from && !public {
                return Err(error(span, "E_PRIVATE", "private module alias"));
            }
            owner = target;
            rest = tail;
        }
        Ok((owner, rest))
    }
    pub fn check_export(&self, t: &Type, span: Span) -> Result<(), Error> {
        if let Type::Data(d) = t {
            if !self.fields[usize::from(d.declaration)].3 {
                return Err(error(
                    span,
                    "E_PRIVATE",
                    "public signature exposes a private type",
                ));
            }
        }
        Ok(())
    }
    pub fn resolve(&self, ty: &mut Type, module: &str, span: Span) -> Result<(), Error> {
        if let Type::Named(path, scalar) = ty {
            let (owner, name) = self.route(module, path, span)?;
            let &(id, sum, public) = self
                .types
                .get(&(owner.to_owned(), name.to_owned()))
                .ok_or_else(|| error(span, "E_TYPE", format!("unknown type {path}")))?;
            if owner != module && !public {
                return Err(error(span, "E_PRIVATE", "private nominal type"));
            }
            let fields = if sum {
                1
            } else {
                self.fields[usize::from(id)].2.len()
            };
            *ty = Type::Data(DataType {
                declaration: id,
                scalar: *scalar,
                sum,
                fields: u8::try_from(fields)
                    .map_err(|_| error(span, "E_LIMIT", "nominal field count overflow"))?,
            });
        }
        Ok(())
    }
    pub fn field(
        &self,
        ty: Type,
        name: &str,
        caller: &str,
        span: Span,
    ) -> Result<(&str, String), Error> {
        if let Type::Data(layout) = ty {
            let (owner, decl, fields, public) = &self.fields[usize::from(layout.declaration)];
            if caller != owner && !public {
                return Err(error(span, "E_PRIVATE", "private field"));
            }
            if !layout.sum {
                if let Some(index) = fields.iter().position(|field| field == name) {
                    let _ = index;
                    return Ok((owner, format!("{decl}::{name}")));
                }
            }
        }
        Err(error(span, "E_TYPE", format!("unknown field {name}")))
    }
}

impl Names {
    pub fn arms(&self, t: &Type, patterns: [&str; 2], span: Span) -> Result<bool, Error> {
        let Type::Data(layout) = t else {
            return Err(error(span, "E_TYPE", "match requires a binary enum"));
        };
        if !layout.sum {
            return Err(error(span, "E_TYPE", "match requires a binary enum"));
        }
        let variants = &self.variants[usize::from(layout.declaration)];
        if patterns == [&variants[0], &variants[1]] {
            Ok(false)
        } else if patterns == [&variants[1], &variants[0]] {
            Ok(true)
        } else {
            Err(error(
                span,
                "E_EXHAUSTIVE",
                "each enum variant must appear exactly once",
            ))
        }
    }
}
