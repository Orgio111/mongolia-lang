use super::*;
use crate::frontend::DataOp;

impl Writer {
    fn guard(&mut self, condition: &str, code: i64, span: Span) {
        if self.native {
            self.traps.insert((code, span.start, span.end));
        }
        writeln!(self.text, "    scf.if {condition} {{").expect("String writer");
        let tag = self.integer(code);
        let start = self.integer(span.start as i64);
        let end = self.integer(span.end as i64);
        self.line(format!(
            "func.call @mn_fail({tag}, {start}, {end}) : (i64, i64, i64) -> ()"
        ));
        self.line("}");
    }
    fn checked_integer(&mut self, op: Op, a: &str, b: &str, span: Span) -> String {
        if op == Op::Div {
            let zero = self.integer(0);
            let bad = self.val(format!("arith.cmpi eq, {b}, {zero} : i64"));
            self.guard(&bad, 1, span);
            let min = self.integer(i64::MIN);
            let neg = self.integer(-1);
            let lhs = self.val(format!("arith.cmpi eq, {a}, {min} : i64"));
            let rhs = self.val(format!("arith.cmpi eq, {b}, {neg} : i64"));
            let bad = self.val(format!("arith.andi {lhs}, {rhs} : i1"));
            self.guard(&bad, 2, span);
            return self.val(format!("arith.divsi {a}, {b} : i64"));
        }
        let name = match op {
            Op::Add => "addi",
            Op::Mul => "muli",
            _ => "subi",
        };
        let a = self.val(format!("arith.extsi {a} : i64 to i128"));
        let b = self.val(format!("arith.extsi {b} : i64 to i128"));
        let wide = self.val(format!("arith.{name} {a}, {b} : i128"));
        let value = self.val(format!("arith.trunci {wide} : i128 to i64"));
        let check = self.val(format!("arith.extsi {value} : i64 to i128"));
        let bad = self.val(format!("arith.cmpi ne, {wide}, {check} : i128"));
        self.guard(&bad, if self.native && op == Op::Neg { 3 } else { 2 }, span);
        value
    }
    fn cell(&mut self, v: &str, i: usize, vector: &str, scalar: &str) -> String {
        self.val(format!("vector.extract {v}[{i}] : {scalar} from {vector}"))
    }
    fn insert(&mut self, x: &str, v: &str, i: usize, vector: &str, scalar: &str) -> String {
        self.val(format!(
            "vector.insert {x}, {v}[{i}] : {scalar} into {vector}"
        ))
    }
    fn matmul(&mut self, a: &Val, b: &Val, span: Span) -> Result<String, Error> {
        let (Type::Tensor(m, k), Type::Tensor(_, n)) = (&a.ty, &b.ty) else {
            return Err(invalid("invalid MIR matrix operands"));
        };
        let left = layout(&a.ty, span)?;
        let right = layout(&b.ty, span)?;
        let out = layout(&Type::Tensor(*m, *n), span)?;
        if self.native {
            let one = self.integer(1);
            let mut slot =
                |ty: &str| self.val(format!("llvm.alloca {one} x {ty} : (i64) -> !llvm.ptr"));
            let x = slot(&left);
            let y = slot(&right);
            let z = slot(&out);
            self.line(format!("llvm.store {}, {x} : {left}, !llvm.ptr", a.name));
            self.line(format!("llvm.store {}, {y} : {right}, !llvm.ptr", b.name));
            let rows = self.integer(*m as i64);
            let inner = self.integer(*k as i64);
            let cols = self.integer(*n as i64);
            self.line(format!("func.call @mn_matmul_v1({x}, {y}, {z}, {rows}, {inner}, {cols}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()"));
            return Ok(self.val(format!("llvm.load {z} : !llvm.ptr -> {out}")));
        }
        let zero = self.val("arith.constant 0.0 : f64");
        let mut result = self.val(format!("arith.constant dense<0.0> : {out}"));
        for i in 0..*m {
            for j in 0..*n {
                let mut sum = zero.clone();
                for q in 0..*k {
                    let x = self.cell(&a.name, i * k + q, &left, "f64");
                    let y = self.cell(&b.name, q * n + j, &right, "f64");
                    let product = self.val(format!("arith.mulf {x}, {y} : f64"));
                    sum = self.val(format!("arith.addf {sum}, {product} : f64"));
                }
                result = self.insert(&sum, &result, i * n + j, &out, "f64");
            }
        }
        Ok(result)
    }
    fn mark(&mut self, i: i64) {
        let v = self.integer(i);
        self.line(format!("func.call @mn_mark({v}) : (i64) -> ()"));
    }
    fn print(&mut self, v: &Val, span: Span) -> Result<(), Error> {
        let x = &v.name;
        match v.ty {
            Type::F64 => self.line(format!("func.call @mn_f({x}) : (f64) -> ()")),
            Type::I64 => self.line(format!("func.call @mn_i({x}) : (i64) -> ()")),
            Type::Bool => {
                let yes = self.integer(5);
                let no = self.integer(4);
                let t = self.val(format!("arith.select {x}, {yes}, {no} : i64"));
                self.line(format!("func.call @mn_mark({t}) : (i64) -> ()"));
            }
            Type::Unit => self.mark(6),
            Type::Tensor(r, c) => {
                let ty = layout(&v.ty, span)?;
                self.mark(1);
                for i in 0..r {
                    if i > 0 {
                        self.mark(3);
                    }
                    self.mark(1);
                    for j in 0..c {
                        if j > 0 {
                            self.mark(3);
                        }
                        let cell = self.cell(x, i * c + j, &ty, "f64");
                        self.line(format!("func.call @mn_f({cell}) : (f64) -> ()"));
                    }
                    self.mark(2);
                }
                self.mark(2);
            }
            _ => return Err(unsupported(span, "unsupported MLIR output type")),
        }
        self.mark(0);
        Ok(())
    }

    fn call(&mut self, id: usize, inputs: &[Val], out: &str, span: Span) -> Result<String, Error> {
        let values = inputs
            .iter()
            .map(|x| x.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let types = inputs
            .iter()
            .map(|x| layout(&x.ty, span))
            .collect::<Result<Vec<_>, _>>()?
            .join(", ");
        Ok(self.val(format!("func.call @f{id}({values}) : ({types}) -> {out}")))
    }

    pub(super) fn operation(
        &mut self,
        m: &Module<TypedInst>,
        t: &TypedInst,
        args: &[Val],
        locals: &mut Vec<Val>,
    ) -> Result<Option<String>, Error> {
        use Op::*;
        let Inst { span, op } = t.inst;
        let out = t
            .output
            .as_ref()
            .map(|(_, ty)| layout(ty, span))
            .transpose()?
            .unwrap_or_default();
        let result = match op {
            Statement | Enter(_) | Drop => return Ok(None),
            Bind => {
                locals.push(args[0].clone());
                return Ok(None);
            }
            BindAt(slot) => {
                if slot != locals.len() {
                    return Err(unsupported(
                        span,
                        "non-contiguous local binding is not supported by MLIR",
                    ));
                }
                locals.push(args[0].clone());
                return Ok(None);
            }
            Local(id) => locals
                .get(id)
                .map(|value| value.name.clone())
                .ok_or_else(|| {
                    unsupported(
                        span,
                        "local read across MLIR block boundary is not supported",
                    )
                })?,
            Take(_) => {
                return Err(unsupported(span, "move is not supported by MLIR lowering"));
            }
            Const(k) => match &m.constants[k] {
                Literal::Int(x) => self.integer(*x),
                Literal::Float(bits) => self.val(format!("arith.constant 0x{bits:016X} : f64")),
                Literal::Bool(x) => self.val(format!("arith.constant {x}")),
                _ => return Err(unsupported(span, "unsupported MLIR literal")),
            },
            Print => {
                self.print(&args[0], span)?;
                return Ok(None);
            }
            Call(id, _) => self.call(id, args, &out, span)?,
            UnitReturn => {
                let v = self.val("arith.constant false");
                self.line(format!("return {v} : i1"));
                return Ok(None);
            }
            Return => {
                self.line(format!(
                    "return {} : {}",
                    args[0].name,
                    layout(&args[0].ty, span)?
                ));
                return Ok(None);
            }
            Jump(b) => {
                self.line(format!("cf.br ^bb{b}"));
                return Ok(None);
            }
            Branch(y, n) => {
                self.line(format!("cf.cond_br {}, ^bb{y}, ^bb{n}", args[0].name));
                return Ok(None);
            }
            Neg if args[0].ty == Type::F64 => {
                self.val(format!("arith.negf {} : f64", args[0].name))
            }
            Neg => {
                let zero = self.integer(0);
                self.checked_integer(Neg, &zero, &args[0].name, span)
            }
            Add | Sub | Mul | Div if args[0].ty == Type::I64 => {
                self.checked_integer(op, &args[0].name, &args[1].name, span)
            }
            Add | Sub | Mul | Div if args[0].ty == Type::F64 => {
                let name = match op {
                    Add => "addf",
                    Sub => "subf",
                    Mul => "mulf",
                    _ => "divf",
                };
                self.val(format!(
                    "arith.{name} {}, {} : f64",
                    args[0].name, args[1].name
                ))
            }
            Eq | Ne | Lt | Le | Gt | Ge => {
                let name = match (&args[0].ty, op) {
                    (Type::F64, Eq) => "cmpf oeq",
                    (Type::F64, Ne) => "cmpf une",
                    (Type::F64, Lt) => "cmpf olt",
                    (Type::F64, Le) => "cmpf ole",
                    (Type::F64, Gt) => "cmpf ogt",
                    (Type::F64, _) => "cmpf oge",
                    (_, Eq) => "cmpi eq",
                    (_, Ne) => "cmpi ne",
                    (_, Lt) => "cmpi slt",
                    (_, Le) => "cmpi sle",
                    (_, Gt) => "cmpi sgt",
                    _ => "cmpi sge",
                };
                self.val(format!(
                    "arith.{name}, {}, {} : {}",
                    args[0].name,
                    args[1].name,
                    layout(&args[0].ty, span)?
                ))
            }
            And | Or => {
                let name = if op == And { "andi" } else { "ori" };
                self.val(format!(
                    "arith.{name} {}, {} : i1",
                    args[0].name, args[1].name
                ))
            }
            Not => {
                let yes = self.val("arith.constant true");
                self.val(format!("arith.xori {}, {yes} : i1", args[0].name))
            }
            Tensor(..) => {
                let mut v = self.val(format!("arith.constant dense<0.0> : {out}"));
                for (i, x) in args.iter().enumerate() {
                    v = self.insert(&x.name, &v, i, &out, "f64");
                }
                v
            }
            Matmul => self.matmul(&args[0], &args[1], span)?,
            Data(id, _, arity) => {
                if arity != 1 {
                    return Err(unsupported(
                        span,
                        "multi-field nominal values are not supported by MLIR",
                    ));
                }
                let ty = "vector<2xi64>";
                match DataOp::decode(id) {
                    Some(DataOp::Record | DataOp::First | DataOp::Second) => {
                        let tag = i64::from(DataOp::decode(id) == Some(DataOp::Second));
                        let v = self.val(format!("arith.constant dense<[{tag}, 0]> : {ty}"));
                        self.insert(&args[0].name, &v, 1, ty, "i64")
                    }
                    Some(DataOp::Payload | DataOp::Tag) => {
                        layout(&args[0].ty, span)?;
                        self.cell(
                            &args[0].name,
                            usize::from(DataOp::decode(id) == Some(DataOp::Payload)),
                            ty,
                            "i64",
                        )
                    }
                    Some(DataOp::Field(_)) => {
                        return Err(unsupported(
                            span,
                            "multi-field nominal field access is not supported by MLIR",
                        ))
                    }
                    None => return Err(invalid("invalid MIR nominal instruction")),
                }
            }
            Case(first, second, _) => {
                let v = &args[0].name;
                let tag = self.cell(v, 0, "vector<2xi64>", "i64");
                let x = self.cell(v, 1, "vector<2xi64>", "i64");
                let zero = self.integer(0);
                let cond = self.val(format!("arith.cmpi eq, {tag}, {zero} : i64"));
                let result = format!("%v{}", self.next);
                self.next += 1;
                writeln!(self.text, "    {result} = scf.if {cond} -> ({out}) {{")
                    .expect("String writer");
                let input = [Val {
                    name: x,
                    ty: Type::I64,
                }];
                let yes = self.call(first, &input, &out, span)?;
                self.line(format!("scf.yield {yes} : {out}"));
                self.text.push_str("    } else {\n");
                let no = self.call(second, &input, &out, span)?;
                self.line(format!("scf.yield {no} : {out}"));
                self.line("}");
                result
            }
            _ => {
                return Err(unsupported(
                    span,
                    format!("unsupported MIR operation {op:?}"),
                ))
            }
        };
        Ok(Some(result))
    }
}
