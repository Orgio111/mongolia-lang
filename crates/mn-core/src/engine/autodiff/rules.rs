//! Emit straight-line primal and derivative code using existing typed language operations.
use super::{
    graph::{Graph, Rule},
    Mode,
};
use crate::frontend::{Builtin, Error, Expr, ExprKind, Function, Span, Stmt, Type};

const BODY_NODES: usize = 65_536;
const BODY_CELLS: usize = 1_000_000;
const PROGRAM_NODES: usize = 250_000;
const PROGRAM_CELLS: usize = 4_000_000;

#[derive(Default)]
pub(super) struct Budget {
    nodes: usize,
    cells: usize,
}

fn limit(span: Span) -> Error {
    Error {
        span,
        code: "E_LIMIT",
        detail: "derivative code or retained value budget exceeded".into(),
    }
}

fn cells(ty: &Type, span: Span) -> Result<usize, Error> {
    match ty {
        Type::F64 => Ok(1),
        Type::Tensor(r, c) => r.checked_mul(*c).ok_or_else(|| limit(span)),
        _ => Err(Error {
            span,
            code: "E_AD",
            detail: "differentiation requires f64 or a real matrix".into(),
        }),
    }
}

// Derivative expressions have bounded depth. Every intermediate graph edge names a binding.
fn expression_size(expr: &Expr) -> usize {
    1 + match &expr.kind {
        ExprKind::Neg(x) => expression_size(x),
        ExprKind::Binary(_, x, y) => expression_size(x) + expression_size(y),
        ExprKind::Builtin(_, args) => args.iter().map(expression_size).sum(),
        ExprKind::Tensor(rows) => rows.iter().flatten().map(expression_size).sum(),
        _ => 0,
    }
}

fn primal(id: usize) -> String {
    format!("p{id}")
}

#[derive(Clone, Copy)]
struct At(Span);
impl At {
    fn expr(self, kind: ExprKind) -> Expr {
        Expr { kind, span: self.0 }
    }
    fn read(self, name: &str) -> Expr {
        self.expr(ExprKind::Var(name.into()))
    }
    fn p(self, id: usize) -> Expr {
        self.read(&primal(id))
    }
    fn scalar(self, value: f64) -> Expr {
        self.expr(ExprKind::Float(value))
    }
    fn bin(self, op: char, x: Expr, y: Expr) -> Expr {
        self.expr(ExprKind::Binary(op, Box::new(x), Box::new(y)))
    }
    fn call(self, op: Builtin, args: Vec<Expr>) -> Expr {
        self.expr(ExprKind::Builtin(op, args))
    }
    fn transpose(self, x: Expr) -> Expr {
        self.call(Builtin::Transpose, vec![x])
    }
    fn fill(self, template: usize, scalar: Expr) -> Expr {
        self.call(Builtin::AdFill, vec![self.p(template), scalar])
    }
    fn zero(self, ty: &Type, template: usize) -> Expr {
        if *ty == Type::F64 {
            self.scalar(0.0)
        } else {
            self.fill(template, self.scalar(0.0))
        }
    }
    fn neg(self, x: Expr, ty: &Type, template: usize) -> Expr {
        if *ty == Type::F64 {
            self.expr(ExprKind::Neg(Box::new(x)))
        } else {
            self.bin('*', self.fill(template, self.scalar(-1.0)), x)
        }
    }
    fn matrix(self, cols: usize, cells: &[usize], mut cell: impl FnMut(usize) -> Expr) -> Expr {
        let rows = cells
            .chunks(cols)
            .map(|row| row.iter().map(|id| cell(*id)).collect())
            .collect();
        self.expr(ExprKind::Tensor(rows))
    }
}

struct Emitter {
    span: Span,
    body: Vec<Stmt>,
    used: Budget,
    remaining: Budget,
}

impl Emitter {
    fn charge(&mut self, nodes: usize, cells: usize, span: Span) -> Result<(), Error> {
        if nodes > self.remaining.nodes || cells > self.remaining.cells {
            return Err(limit(span));
        }
        self.remaining.nodes -= nodes;
        self.remaining.cells -= cells;
        self.used.nodes += nodes;
        self.used.cells += cells;
        self.span.start = self.span.start.min(span.start);
        self.span.end = self.span.end.max(span.end);
        Ok(())
    }
    fn bind(&mut self, name: String, ty: &Type, expr: Expr) -> Result<(), Error> {
        self.charge(1 + expression_size(&expr), cells(ty, expr.span)?, expr.span)?;
        self.body.push(Stmt::Let(name, Some(ty.clone()), expr));
        Ok(())
    }
    fn emit_primals(&mut self, graph: &Graph) -> Result<(), Error> {
        for (id, node) in graph.nodes.iter().enumerate().skip(1) {
            let a = At(node.span);
            let expr = match &node.op {
                Rule::Input => return Err(limit(node.span)),
                Rule::Constant(x) => a.scalar(*x),
                Rule::Neg(x) => a.expr(ExprKind::Neg(Box::new(a.p(*x)))),
                Rule::Binary(op, x, y) => a.bin(*op, a.p(*x), a.p(*y)),
                Rule::Transpose(x) => a.transpose(a.p(*x)),
                Rule::Sum(x) => a.call(Builtin::Sum, vec![a.p(*x)]),
                Rule::Exp(x) => a.call(Builtin::Exp, vec![a.p(*x)]),
                Rule::Log(x) => a.call(Builtin::Log, vec![a.p(*x)]),
                Rule::Sqrt(x) => a.call(Builtin::Sqrt, vec![a.p(*x)]),
                Rule::Freeze(x) => a.p(*x),
                Rule::Tensor(r, c, xs) => {
                    if *c == 0 || r.checked_mul(*c) != Some(xs.len()) {
                        return Err(Error {
                            span: node.span,
                            code: "E_HIR",
                            detail: "invalid derivative matrix dimensions".into(),
                        });
                    }
                    a.matrix(*c, xs, |x| a.p(x))
                }
            };
            self.bind(primal(id), &node.ty, expr)?;
        }
        Ok(())
    }
    fn forward(&mut self, graph: &Graph) -> Result<Expr, Error> {
        let mut tangents = vec![None::<String>; graph.nodes.len()];
        tangents[0] = Some("seed".into());
        for (id, node) in graph.nodes.iter().enumerate().skip(1) {
            let a = At(node.span);
            let d = |i: usize| tangents[i].as_ref().map(|n| a.read(n));
            let derivative = match &node.op {
                Rule::Input => return Err(limit(node.span)),
                Rule::Constant(_) | Rule::Freeze(_) => None,
                Rule::Neg(x) => d(*x).map(|e| a.neg(e, &node.ty, id)),
                Rule::Transpose(x) => d(*x).map(|e| a.transpose(e)),
                Rule::Sum(x) => d(*x).map(|e| a.call(Builtin::Sum, vec![e])),
                Rule::Exp(x) => d(*x).map(|u| a.bin('*', a.p(id), u)),
                Rule::Log(x) => d(*x).map(|u| a.bin('/', u, a.p(*x))),
                Rule::Sqrt(x) => d(*x).map(|u| a.bin('/', u, a.bin('*', a.scalar(2.0), a.p(id)))),
                Rule::Tensor(_, c, xs) => xs
                    .iter()
                    .any(|&i| tangents[i].is_some())
                    .then(|| a.matrix(*c, xs, |i| d(i).unwrap_or_else(|| a.scalar(0.0)))),
                Rule::Binary(op, x, y) => {
                    let (x, y) = (*x, *y);
                    let (left, right) = match op {
                        '+' | '-' => (d(x), d(y)),
                        '*' | '@' => (
                            d(x).map(|u| a.bin(*op, u, a.p(y))),
                            d(y).map(|v| a.bin(*op, a.p(x), v)),
                        ),
                        '/' => (d(x), d(y).map(|v| a.bin('*', a.p(id), v))),
                        _ => return Err(limit(node.span)),
                    };
                    let subtract = matches!(op, '-' | '/');
                    let combined = match (left, right) {
                        (Some(l), Some(r)) => Some(a.bin(if subtract { '-' } else { '+' }, l, r)),
                        (None, Some(r)) if subtract => Some(a.neg(r, &node.ty, id)),
                        (one, other) => one.or(other),
                    };
                    if *op == '/' {
                        combined.map(|e| a.bin('/', e, a.p(y)))
                    } else {
                        combined
                    }
                }
            };
            if let Some(expr) = derivative {
                let name = format!("d{id}");
                self.bind(name.clone(), &node.ty, expr)?;
                tangents[id] = Some(name);
            }
        }
        let result = &graph.nodes[graph.result];
        let a = At(result.span);
        Ok(tangents[graph.result]
            .as_ref()
            .map_or_else(|| a.zero(&result.ty, graph.result), |s| a.read(s)))
    }
    fn reverse(&mut self, graph: &Graph, mode: Mode) -> Result<Expr, Error> {
        let mut bars = vec![None::<String>; graph.nodes.len()];
        // Constant-only subgraphs neither contribute to the input nor require pullbacks.
        let mut active = Vec::with_capacity(graph.nodes.len());
        for node in &graph.nodes {
            let depends = match &node.op {
                Rule::Input => true,
                Rule::Constant(_) | Rule::Freeze(_) => false,
                Rule::Neg(x)
                | Rule::Transpose(x)
                | Rule::Sum(x)
                | Rule::Exp(x)
                | Rule::Log(x)
                | Rule::Sqrt(x) => active[*x],
                Rule::Binary(_, x, y) => active[*x] || active[*y],
                Rule::Tensor(_, _, xs) => xs.iter().any(|&i| active[i]),
            };
            active.push(depends);
        }
        if matches!(mode, Mode::Grad) {
            let out = &graph.nodes[graph.result];
            self.bind("seed".into(), &Type::F64, At(out.span).scalar(1.0))?;
        }
        bars[graph.result] = Some("seed".into());
        for (id, node) in graph.nodes.iter().enumerate().rev() {
            let Some(g) = bars[id].clone() else {
                continue;
            };
            let a = At(node.span);
            let seed = || a.read(&g);
            let mut contribute = |to: usize, expr: Expr| -> Result<(), Error> {
                if !active[to] {
                    return Ok(());
                }
                let sum = if let Some(prev) = &bars[to] {
                    a.bin('+', a.read(prev), expr)
                } else {
                    expr
                };
                let name = format!("b{}", self.body.len());
                self.bind(name.clone(), &graph.nodes[to].ty, sum)?;
                bars[to] = Some(name);
                Ok(())
            };
            match &node.op {
                Rule::Input | Rule::Constant(_) | Rule::Freeze(_) => {}
                Rule::Neg(x) => contribute(*x, a.neg(seed(), &node.ty, id))?,
                Rule::Sum(x) => contribute(*x, a.fill(*x, seed()))?,
                Rule::Exp(x) => contribute(*x, a.bin('*', seed(), a.p(id)))?,
                Rule::Log(x) => contribute(*x, a.bin('/', seed(), a.p(*x)))?,
                Rule::Sqrt(x) => {
                    contribute(*x, a.bin('/', seed(), a.bin('*', a.scalar(2.0), a.p(id))))?
                }
                Rule::Transpose(x) => contribute(*x, a.transpose(seed()))?,
                Rule::Tensor(_, _, xs) => {
                    for (index, &x) in xs.iter().enumerate() {
                        let i = i64::try_from(index).map_err(|_| limit(node.span))?;
                        contribute(
                            x,
                            a.call(Builtin::AdCell, vec![seed(), a.expr(ExprKind::Int(i))]),
                        )?;
                    }
                }
                Rule::Binary(op, x, y) => {
                    let (x, y) = (*x, *y);
                    let (l, r) = match op {
                        '+' => (seed(), seed()),
                        '-' => (seed(), a.neg(seed(), &node.ty, id)),
                        '*' => (a.bin('*', seed(), a.p(y)), a.bin('*', seed(), a.p(x))),
                        '/' => (
                            a.bin('/', seed(), a.p(y)),
                            a.neg(
                                a.bin('/', a.bin('*', seed(), a.p(id)), a.p(y)),
                                &node.ty,
                                id,
                            ),
                        ),
                        '@' => (
                            a.bin('@', seed(), a.transpose(a.p(y))),
                            a.bin('@', a.transpose(a.p(x)), seed()),
                        ),
                        _ => return Err(limit(node.span)),
                    };
                    contribute(x, l)?;
                    contribute(y, r)?;
                }
            }
        }
        let input = &graph.nodes[0];
        let a = At(input.span);
        Ok(bars[0]
            .as_ref()
            .map_or_else(|| a.zero(&input.ty, 0), |name| a.read(name)))
    }
}

pub(super) fn generate(
    graph: &Graph,
    mode: Mode,
    name: String,
    span: Span,
    budget: &mut Budget,
) -> Result<Function, Error> {
    let input = &graph.nodes[0].ty;
    let output = &graph.nodes[graph.result].ty;
    if matches!(mode, Mode::Grad) && *output != Type::F64 {
        return Err(Error {
            span,
            code: "E_AD",
            detail: "grad requires a scalar output".into(),
        });
    }
    let mut emitter = Emitter {
        span,
        body: Vec::new(),
        used: Budget::default(),
        remaining: Budget {
            nodes: BODY_NODES.min(PROGRAM_NODES.saturating_sub(budget.nodes)),
            cells: BODY_CELLS.min(PROGRAM_CELLS.saturating_sub(budget.cells)),
        },
    };
    let mut params = vec![(primal(0), input.clone())];
    match mode {
        Mode::Grad => {}
        Mode::Jvp => params.push(("seed".into(), input.clone())),
        Mode::Vjp => params.push(("seed".into(), output.clone())),
    }
    for (_, ty) in &params {
        emitter.charge(0, cells(ty, span)?, span)?;
    }
    emitter.emit_primals(graph)?;
    let (result, expr) = match mode {
        Mode::Jvp => (output.clone(), emitter.forward(graph)?),
        _ => (input.clone(), emitter.reverse(graph, mode)?),
    };
    emitter.charge(1 + expression_size(&expr), 0, expr.span)?;
    emitter.body.push(Stmt::Return(Some(expr)));
    budget.nodes += emitter.used.nodes;
    budget.cells += emitter.used.cells;
    Ok(Function {
        name,
        params,
        result,
        body: emitter.body,
        span: emitter.span,
        meta: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::graph::Node;
    use super::*;

    fn square_graph() -> Graph {
        Graph {
            nodes: vec![
                Node {
                    ty: Type::F64,
                    span: Span { start: 1, end: 10 },
                    op: Rule::Input,
                },
                Node {
                    ty: Type::F64,
                    span: Span { start: 24, end: 27 },
                    op: Rule::Binary('*', 0, 0),
                },
            ],
            result: 1,
        }
    }

    #[test]
    fn repeated_edges_produce_two_contributions_and_one_addition() {
        let graph = square_graph();
        let mut budget = Budget::default();
        let f = generate(
            &graph,
            Mode::Grad,
            "$ad:grad:f".into(),
            Span { start: 7, end: 9 },
            &mut budget,
        )
        .unwrap();
        // Primal, seed, first contribution, accumulating contribution, return.
        assert_eq!(f.body.len(), 5);
        assert_eq!(budget.cells, 5);
        assert_eq!(f.span, Span { start: 1, end: 27 });
        assert!(matches!(
            f.body[3],
            Stmt::Let(
                _,
                Some(Type::F64),
                Expr {
                    kind: ExprKind::Binary('+', _, _),
                    span: Span { start: 24, end: 27 }
                }
            )
        ));
    }

    #[test]
    fn project_expansion_limits_are_atomic() {
        let graph = square_graph();
        for (nodes, cells) in [(PROGRAM_NODES - 1, 0), (0, PROGRAM_CELLS - 1)] {
            let mut budget = Budget { nodes, cells };
            let err = generate(
                &graph,
                Mode::Jvp,
                "$ad:jvp:f".into(),
                Span::default(),
                &mut budget,
            )
            .unwrap_err();
            assert_eq!(err.code, "E_LIMIT");
            assert_eq!(budget.nodes, nodes);
            assert_eq!(budget.cells, cells);
        }
    }
}
