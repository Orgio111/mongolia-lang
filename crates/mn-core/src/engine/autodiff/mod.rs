//! Resolve derivative signatures during typing, then elaborate their checked primal bodies.
use super::{checker, error, hir, Signatures};
use crate::frontend::{AdMode as Mode, Error, Expr, Function, Span, Type};
use std::collections::HashMap;

mod graph;
mod rules;
pub mod tape;

struct Request {
    name: String,
    mode: Mode,
    target: usize,
    span: Span,
}

#[derive(Default)]
pub(super) struct Requests {
    by_name: HashMap<String, usize>,
    ordered: Vec<Request>,
}

impl Requests {
    pub(super) fn len(&self) -> usize {
        self.ordered.len()
    }
    pub(super) fn resolve(
        &mut self,
        name: &str,
        types: &[Type],
        args: &[Expr],
        signatures: &Signatures<'_>,
        span: Span,
    ) -> Result<(usize, Type), Error> {
        let (mode, target) =
            Mode::split(name).ok_or_else(|| error(&span, "E_AD", "invalid derivative request"))?;
        let &(target, function) = signatures
            .get(target)
            .ok_or_else(|| error(&span, "E_NAME", format!("undefined function {target}")))?;
        if function.meta.ad_attr == Some(crate::frontend::AdAttr::NoGrad) {
            return Err(error(
                &span,
                "E_AD",
                "cannot differentiate a @no_grad function",
            ));
        }
        let [(_, input)] = function.params.as_slice() else {
            return Err(error(
                &span,
                "E_AD",
                "AD target requires exactly one parameter",
            ));
        };
        let (expected, result) = mode.signature(input, &function.result, span)?;
        if types.len() != expected.len() {
            return Err(error(
                &span,
                "E_ARGUMENTS",
                format!(
                    "derivative expects {} arguments, found {}",
                    expected.len(),
                    types.len()
                ),
            ));
        }
        for ((want, have), arg) in expected.iter().zip(types).zip(args) {
            if want != have {
                return Err(error(
                    &arg.span,
                    "E_TYPE",
                    format!("expected {want:?}, found {have:?}"),
                ));
            }
        }
        if let Some(&id) = self.by_name.get(name) {
            return Ok((id, result));
        }
        if self.ordered.len() >= 128 {
            return Err(error(
                &span,
                "E_LIMIT",
                "too many derivative specializations",
            ));
        }
        let id = signatures.len() + self.ordered.len();
        self.by_name.insert(name.to_owned(), id);
        self.ordered.push(Request {
            name: name.to_owned(),
            mode,
            target,
            span,
        });
        Ok((id, result))
    }

    pub(super) fn materialize(
        self,
        module: &mut hir::Module,
        signatures: &Signatures<'_>,
    ) -> Result<HashMap<String, Function>, Error> {
        let mut derivatives = HashMap::new();
        let mut budget = rules::Budget::default();
        let first_derivative = module.functions.len();
        for request in self.ordered {
            let graph = graph::extract(module, request.target, first_derivative)?;
            let derived = rules::generate(
                &graph,
                request.mode,
                request.name.clone(),
                request.span,
                &mut budget,
            )?;
            // Generated code consists solely of flat locals and numerical primitives.
            let mut nested = Requests::default();
            let body = checker::lower_body(&derived, signatures, &mut nested)?;
            if !nested.ordered.is_empty() {
                return Err(error(&request.span, "E_AD", "unexpected nested derivative"));
            }
            module.functions.push(body);
            derivatives.insert(request.name, derived);
        }
        Ok(derivatives)
    }
}
