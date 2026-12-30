//! Extract an ordered graph of real-valued operations from type-checked primal HIR.
use crate::engine::{
    area, error,
    hir::{End, Module, Op},
};
use crate::frontend::{Builtin, Error, Span, Type};

const MAX_NODES: usize = 4_096;
const MAX_VISITS: usize = 16_384;
const MAX_CALLS: usize = 32;
const MAX_CELLS: usize = 65_536;

#[derive(Debug)]
pub(super) struct Graph {
    pub(super) nodes: Vec<Node>,
    pub(super) result: usize,
}

#[derive(Debug)]
pub(super) struct Node {
    pub(super) op: Rule,
    pub(super) ty: Type,
    pub(super) span: Span,
}

#[derive(Debug)]
pub(super) enum Rule {
    Input,
    Constant(f64),
    Neg(usize),
    Binary(char, usize, usize),
    Transpose(usize),
    Sum(usize),
    Exp(usize),
    Log(usize),
    Sqrt(usize),
    Freeze(usize),
    Tensor(usize, usize, Vec<usize>),
}

fn unsupported(span: Span, detail: &'static str) -> Error {
    error(&span, "E_AD", detail)
}

fn invalid(span: Span) -> Error {
    error(&span, "E_HIR", "invalid typed HIR")
}

fn is_real(ty: &Type) -> bool {
    matches!(ty, Type::F64 | Type::Tensor(..))
}

struct Builder {
    nodes: Vec<Node>,
    active: Vec<usize>,
    first_derivative: usize,
    visits: usize,
    cells: usize,
}

impl Builder {
    fn visit(&mut self, span: Span) -> Result<(), Error> {
        if self.visits == MAX_VISITS {
            return Err(error(&span, "E_LIMIT", "AD expansion visit limit exceeded"));
        }
        self.visits += 1;
        Ok(())
    }

    fn push(&mut self, op: Rule, ty: &Type, span: Span) -> Result<usize, Error> {
        let cells = match ty {
            Type::F64 => 1,
            Type::Tensor(r, c) => area(*r, *c, &span)?,
            _ => return Err(unsupported(span, "AD requires real values")),
        };
        if self.nodes.len() == MAX_NODES || cells > MAX_CELLS - self.cells {
            return Err(error(
                &span,
                "E_LIMIT",
                "AD graph or primal cell limit exceeded",
            ));
        }
        self.cells += cells;
        let id = self.nodes.len();
        self.nodes.push(Node {
            op,
            ty: ty.clone(),
            span,
        });
        Ok(id)
    }

    fn call(
        &mut self,
        module: &Module,
        id: usize,
        mut slots: Vec<usize>,
        site: Span,
    ) -> Result<usize, Error> {
        self.visit(site)?;
        if id >= self.first_derivative {
            return Err(unsupported(
                site,
                "higher-order differentiation is unsupported",
            ));
        }
        if self.active.contains(&id) {
            return Err(unsupported(site, "AD requires an acyclic call graph"));
        }
        if self.active.len() == MAX_CALLS {
            return Err(error(&site, "E_LIMIT", "AD inline depth limit exceeded"));
        }
        let body = module.functions.get(id).ok_or_else(|| invalid(site))?;
        if body.ad_attr == Some(crate::frontend::AdAttr::NoGrad) {
            return Err(unsupported(
                site,
                "cannot differentiate a @no_grad function",
            ));
        }
        let freeze_ret = body.ad_attr == Some(crate::frontend::AdAttr::Freeze);
        if !is_real(&body.result) || !body.params.iter().all(is_real) {
            return Err(unsupported(
                site,
                "AD requires real parameter and return types",
            ));
        }
        if body.params.len() != slots.len() {
            return Err(invalid(site));
        }

        self.active.push(id);
        let mut stack = Vec::new();
        for statement in &body.statements {
            let span = statement.ops.last().map_or(body.span, |n| n.span);
            self.visit(span)?;
            // Reject effects at their enclosing expression, including print with a discrete value.
            match statement.end {
                End::Print => return Err(unsupported(span, "AD cannot differentiate output")),
                End::Spawn { .. } => {
                    return Err(unsupported(span, "AD cannot differentiate spawn blocks"))
                }
                End::Each(_) | End::TryBind(..) => {
                    return Err(unsupported(span, "AD requires straight-line control flow"));
                }
                _ => {}
            }
            for h in &statement.ops {
                self.visit(h.span)?;
                let value = self.operation(module, h, &slots, &mut stack)?;
                stack.push(value);
            }
            let [value] = stack.as_slice() else {
                return Err(invalid(span));
            };
            match statement.end {
                End::Bind(slot, _) if slot == slots.len() => slots.push(*value),
                End::Return(true) => {
                    self.active.pop();
                    let out = *value;
                    return if freeze_ret {
                        self.push(Rule::Freeze(out), &body.result, site)
                    } else {
                        Ok(out)
                    };
                }
                End::Discard => {}
                _ => return Err(invalid(span)),
            }
            stack.clear();
        }
        Err(invalid(body.span))
    }

    fn operation(
        &mut self,
        module: &Module,
        h: &crate::engine::hir::Node,
        slots: &[usize],
        stack: &mut Vec<usize>,
    ) -> Result<usize, Error> {
        let span = h.span;
        let pop = |stack: &mut Vec<usize>| stack.pop().ok_or_else(|| invalid(span));
        let rule = match &h.op {
            Op::Read(slot) => return slots.get(*slot).copied().ok_or_else(|| invalid(span)),
            Op::Take(_) => {
                return Err(unsupported(
                    span,
                    "move is not supported by automatic differentiation",
                ));
            }
            Op::Call(callee) => {
                if *callee >= self.first_derivative {
                    return Err(unsupported(
                        span,
                        "higher-order differentiation is unsupported",
                    ));
                }
                let function = module.functions.get(*callee).ok_or_else(|| invalid(span))?;
                let args = take_tail(stack, function.params.len(), span)?;
                return self.call(module, *callee, args, span);
            }
            Op::Float(bits) => Rule::Constant(f64::from_bits(*bits)),
            Op::Neg => Rule::Neg(pop(stack)?),
            Op::Binary(op @ ('+' | '-' | '*' | '/' | '@')) => {
                let right = pop(stack)?;
                let left = pop(stack)?;
                Rule::Binary(*op, left, right)
            }
            Op::Builtin(Builtin::Transpose, 1) => Rule::Transpose(pop(stack)?),
            Op::Builtin(Builtin::Sum, 1) => Rule::Sum(pop(stack)?),
            Op::Builtin(Builtin::Exp, 1) => Rule::Exp(pop(stack)?),
            Op::Builtin(Builtin::Log, 1) => Rule::Log(pop(stack)?),
            Op::Builtin(Builtin::Sqrt, 1) => Rule::Sqrt(pop(stack)?),
            Op::Builtin(Builtin::StopGrad, 1) => Rule::Freeze(pop(stack)?),
            Op::Tensor(r, c) => {
                let cells = area(*r, *c, &span)?;
                Rule::Tensor(*r, *c, take_tail(stack, cells, span)?)
            }
            _ => return Err(unsupported(span, "operation has no derivative rule")),
        };
        self.push(rule, &h.ty, span)
    }
}

fn take_tail(stack: &mut Vec<usize>, count: usize, span: Span) -> Result<Vec<usize>, Error> {
    let start = stack
        .len()
        .checked_sub(count)
        .ok_or_else(|| invalid(span))?;
    Ok(stack.split_off(start))
}

pub(super) fn extract(module: &Module, id: usize, first_derivative: usize) -> Result<Graph, Error> {
    let target = module
        .functions
        .get(id)
        .ok_or_else(|| invalid(Span::default()))?;
    let [input] = target.params.as_slice() else {
        return Err(unsupported(
            target.span,
            "AD target requires exactly one parameter",
        ));
    };
    if !is_real(input) || !is_real(&target.result) {
        return Err(unsupported(
            target.span,
            "AD requires real parameter and return types",
        ));
    }
    let mut builder = Builder {
        nodes: Vec::new(),
        active: Vec::new(),
        first_derivative,
        visits: 0,
        cells: 0,
    };
    let input_id = builder.push(Rule::Input, input, target.span)?;
    let result = builder.call(module, id, vec![input_id], target.span)?;
    Ok(Graph {
        nodes: builder.nodes,
        result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::validate;
    use crate::frontend::parse;

    fn build(source: &str, cutoff: usize) -> Result<Graph, Error> {
        let program = parse(source)?;
        let checked = validate(&program)?;
        let id = checked.signatures.get("loss").unwrap().0;
        extract(&checked.hir, id, cutoff)
    }

    #[test]
    fn nested_call_aliases_keep_order_types_and_spans() {
        let src = "fn sub(a:f64,b:f64)->f64{return a-b;} fn loss(x:f64)->f64{let t=x*x;return sub(t,x);} fn main(){}";
        let g = build(src, usize::MAX).unwrap();
        assert_eq!(g.result, 2);
        assert_eq!(g.nodes.len(), 3);
        assert!(matches!(g.nodes[1].op, Rule::Binary('*', 0, 0)));
        assert!(matches!(g.nodes[2].op, Rule::Binary('-', 1, 0)));
        assert_eq!(g.nodes[2].ty, Type::F64);
        let span = g.nodes[2].span;
        assert_eq!(&src[span.start..span.end], "a-b");
    }

    #[test]
    fn discarded_effect_and_recursive_call_are_rejected_at_their_origin() {
        for (text, point) in [
            ("fn f(x:f64)->f64{print(x);return x;}", "x"),
            ("fn f(x:f64)->f64{return f(x);}", "f(x)"),
        ] {
            let source = format!("{text} fn loss(x:f64)->f64{{ f(x);return x;}} fn main(){{}}");
            let err = build(&source, usize::MAX).unwrap_err();
            assert_eq!(err.code, "E_AD");
            assert_eq!(&source[err.span.start..err.span.end], point);
        }
    }

    #[test]
    fn generated_derivatives_are_rejected_at_call_sites() {
        let src = "fn loss(x:f64)->f64{return generated(x);} fn generated(x:f64)->f64{return x;} fn main(){}";
        assert_eq!(build(src, 1).unwrap_err().code, "E_AD");
    }

    #[test]
    fn summed_transposed_tensor_literal_has_a_topological_cell_order() {
        let src = "import std::tensor as t; fn loss(x:f64)->f64{return t::sum(t::transpose([[x,2.0]]));} fn main(){}";
        let program = crate::frontend::project::Sources::default()
            .parse(src.into(), |_| Err("unexpected module".into()))
            .unwrap();
        let checked = validate(&program).unwrap();
        let id = checked.signatures.get("loss").unwrap().0;
        let graph = extract(&checked.hir, id, usize::MAX).unwrap();
        assert_eq!(graph.result, 4);
        assert!(matches!(graph.nodes[1].op, Rule::Constant(x) if x == 2.0));
        assert!(matches!(&graph.nodes[2].op, Rule::Tensor(1, 2, v) if v.as_slice() == [0, 1]));
        assert!(matches!(graph.nodes[3].op, Rule::Transpose(2)));
        assert_eq!(graph.nodes[3].ty, Type::Tensor(2, 1));
        assert!(matches!(graph.nodes[4].op, Rule::Sum(3)));
    }

    #[test]
    fn rejection_of_large_input_and_acyclic_expansion() {
        let src = "fn loss(x:Tensor<f64,[257,256]>)->Tensor<f64,[257,256]>{return x;} fn main(){}";
        assert_eq!(build(src, usize::MAX).unwrap_err().code, "E_LIMIT");
        let mut src = String::from("fn g0(x:f64)->f64{return x;}");
        for i in 1..20 {
            src.push_str(&format!(
                "fn g{i}(x:f64)->f64{{return g{}(g{}(x));}}",
                i - 1,
                i - 1
            ));
        }
        src.push_str("fn loss(x:f64)->f64{return g19(x);} fn main(){}");
        assert_eq!(build(&src, usize::MAX).unwrap_err().code, "E_LIMIT");
    }
}
