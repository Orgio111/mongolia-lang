use super::*;
use std::collections::HashMap;

impl CheckedProgram<'_> {
    pub fn mir(&self) -> Result<Mir, Error> {
        self.hir.verify()?;
        let mut constants = Vec::new();
        let mut ids = HashMap::new();
        let mut literal = |k: Literal| {
            Op::Const(*ids.entry(k.clone()).or_insert_with(|| {
                let id = constants.len();
                constants.push(k);
                id
            }))
        };

        let mut functions = Vec::new();
        for f in &self.hir.functions {
            let mut builder = CfgBuilder::new(f.params.clone(), f.result.clone(), f.span);
            if f.is_extern_decl {
                builder.emit(Op::Unreachable, f.span);
            } else {
                for stmt in &f.statements {
                    builder.lower_statement(stmt, &mut literal, &self.hir)?;
                }
                builder.finalize();
            }
            let (params, result, blocks) = builder.build();
            functions.push(Function {
                params,
                result,
                blocks,
            });
        }
        Mir::from_ops(Module {
            constants,
            entry: self.hir.entry,
            functions,
        })
    }
}

struct CfgBuilder {
    params: Vec<Type>,
    result: Type,
    span: Span,
    blocks: Vec<Vec<Inst>>,
    current_block: usize,
    loop_stack: Vec<LoopContext>,
    /// Blocks that need to be sealed with a terminal instruction
    pending_blocks: Vec<usize>,
}

struct LoopContext {
    exit_block: usize,
    continue_block: usize,
    clear_iter_on_break: bool,
}

impl CfgBuilder {
    fn new(params: Vec<Type>, result: Type, span: Span) -> Self {
        let blocks = vec![Vec::new()]; // entry block 0
        Self {
            params,
            result,
            span,
            blocks,
            current_block: 0,
            loop_stack: Vec::new(),
            pending_blocks: Vec::new(),
        }
    }

    fn emit(&mut self, op: Op, span: Span) {
        self.blocks[self.current_block].push(Inst { op, span });
    }

    fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(Vec::new());
        id
    }

    fn switch_block(&mut self, block: usize) {
        self.current_block = block;
    }

    fn seal_current_block(&mut self) {
        self.pending_blocks.push(self.current_block);
    }

    fn push_loop(&mut self, exit_block: usize, continue_block: usize, clear_iter_on_break: bool) {
        self.loop_stack.push(LoopContext {
            exit_block,
            continue_block,
            clear_iter_on_break,
        });
    }

    fn pop_loop(&mut self) -> Result<LoopContext, Error> {
        self.loop_stack
            .pop()
            .ok_or_else(|| invalid("loop stack underflow"))
    }

    fn current_loop(&self) -> Result<&LoopContext, Error> {
        self.loop_stack
            .last()
            .ok_or_else(|| invalid("break/continue outside loop"))
    }

    fn lower_statement(
        &mut self,
        stmt: &hir::Statement,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
    ) -> Result<(), Error> {
        let stmt_start_block = self.blocks[self.current_block].len();
        self.emit(Op::Statement, self.span);
        let n = stmt.ops.len();
        let mut opens = vec![Vec::new(); n];
        let mut starts = Vec::new();
        let mut depths = vec![0; n];
        let mut arities = Vec::new();
        use hir::Op as H;
        for (j, node) in stmt.ops.iter().enumerate() {
            let arity = match node.op {
                H::Builtin(_, n) => n,
                H::Case(..) | H::Neg | H::Not | H::Cast(_) => 1,
                H::Data(_, _, n) => n,
                H::Binary(_) => 2,
                H::Call(id) => hir.functions[id].params.len(),
                H::Tensor(r, c) => area(r, c, &node.span)?,
                _ => 0,
            };
            let base = starts
                .len()
                .checked_sub(arity)
                .ok_or_else(|| invalid("invalid HIR arity"))?;
            let first = starts.get(base).copied().unwrap_or(j);
            starts.truncate(base);
            starts.push(first);
            opens[first].push(j);
            arities.push(arity);
        }
        let mut pending = vec![0];
        for j in (0..n).rev() {
            let d = pending.pop().ok_or_else(|| invalid("invalid HIR depth"))?;
            depths[j] = d;
            pending.extend(std::iter::repeat_n(d + 1, arities[j]));
        }
        for (j, node) in stmt.ops.iter().enumerate() {
            for &k in opens[j].iter().rev() {
                self.emit(Op::Enter(depths[k]), stmt.ops[k].span);
            }
            let op = match &node.op {
                H::Case(a, b) => Op::Case(*a, *b, depths[j]),
                H::Data(op, t, n) => Op::Data(op.id(), t.word(), *n),
                H::Builtin(op, n) => Op::Builtin(*op as usize, *n),
                H::Int(x) => literal(Literal::Int(*x)),
                H::Float(x) => literal(Literal::Float(*x)),
                H::Bool(x) => literal(Literal::Bool(*x)),
                H::Str(x) => literal(Literal::Text(x.clone())),
                H::Read(k) => Op::Local(*k),
                H::Take(k) => Op::Take(*k),
                H::Neg => Op::Neg,
                H::Call(k) => Op::Call(*k, depths[j]),
                H::Tensor(r, c) => Op::Tensor(*r, *c),
                H::Cast(Type::F64) => Op::F64,
                H::Cast(Type::I64) => Op::I64,
                H::Cast(Type::U8) => Op::U8,
                H::Cast(Type::U16) => Op::U16,
                H::Cast(Type::U32) => Op::U32,
                H::Cast(Type::U64) => Op::U64,
                H::Cast(Type::F16) => Op::F16,
                H::Cast(Type::F32) => Op::F32,
                H::Cast(Type::BF16) => Op::BF16,
                H::Cast(Type::I8) => Op::I8,
                H::Cast(Type::I16) => Op::I16,
                H::Cast(Type::I32) => Op::I32,
                H::Cast(Type::F8E4M3) => Op::F8E4M3,
                H::Cast(Type::I4) => Op::I4,
                H::Cast(Type::Trit) => Op::Trit,
                H::Binary('+') => Op::Add,
                H::Binary('-') => Op::Sub,
                H::Binary('*') => Op::Mul,
                H::Binary('/') => Op::Div,
                H::Binary('@') => Op::Matmul,
                H::Binary('=') => Op::Eq,
                H::Binary('n') => Op::Ne,
                H::Binary('<') => Op::Lt,
                H::Binary('l') => Op::Le,
                H::Binary('>') => Op::Gt,
                H::Binary('g') => Op::Ge,
                H::Binary('&') => Op::And,
                H::Binary('|') => Op::Or,
                H::Not => Op::Not,
                _ => return Err(invalid("unsupported HIR operation")),
            };
            self.emit(op, node.span);
        }

        let end_span = stmt.ops.last().map_or(self.span, |n| n.span);
        match &stmt.end {
            hir::End::Each(id) => {
                self.emit(Op::Each(*id), end_span);
            }
            hir::End::TryBind(slot, ..) => {
                self.emit(Op::TryBindAt(*slot), end_span);
            }
            hir::End::Bind(slot, ..) => {
                self.emit(Op::BindAt(*slot), end_span);
            }
            hir::End::AssignTo(slot) => {
                self.emit(Op::AssignAt(*slot), end_span);
            }
            hir::End::Discard => {
                self.emit(Op::Drop, end_span);
            }
            hir::End::Print => {
                self.emit(Op::Print, end_span);
            }
            hir::End::Return(true) => {
                self.emit(Op::Return, end_span);
                self.seal_current_block();
            }
            hir::End::Return(false) => {
                self.emit(Op::UnitReturn, end_span);
                self.seal_current_block();
            }
            hir::End::If {
                then_block,
                else_block,
            } => {
                self.lower_if(then_block, else_block.as_deref(), end_span, literal, hir)?;
            }
            hir::End::For { binder, block } => {
                self.lower_for(*binder, block.as_ref(), end_span, literal, hir)?;
            }
            hir::End::While { block } => {
                self.lower_while(block.as_ref(), stmt_start_block, end_span, literal, hir)?;
            }
            hir::End::Break => {
                self.lower_break(end_span)?;
            }
            hir::End::Continue => {
                self.lower_continue(end_span)?;
            }
        }
        Ok(())
    }

    fn lower_if(
        &mut self,
        then_block: &hir::Block,
        else_block: Option<&hir::Block>,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
    ) -> Result<(), Error> {
        let merge_block = self.new_block();
        let then_block_id = self.new_block();
        let else_block_id = else_block
            .as_ref()
            .map(|_| self.new_block())
            .unwrap_or(merge_block);

        // Emit branch in current block
        self.emit(Op::Branch(then_block_id, else_block_id), span);

        // Lower then block
        self.switch_block(then_block_id);
        for stmt in &then_block.statements {
            self.lower_statement(stmt, literal, hir)?;
        }
        // If then block doesn't end with terminal, jump to merge
        if !self.blocks[self.current_block]
            .last()
            .is_some_and(|i| i.op.terminal())
        {
            self.emit(Op::Jump(merge_block), then_block.span);
        }

        // Lower else block if present
        if let Some(eb) = else_block {
            self.switch_block(else_block_id);
            for stmt in &eb.statements {
                self.lower_statement(stmt, literal, hir)?;
            }
            if !self.blocks[self.current_block]
                .last()
                .is_some_and(|i| i.op.terminal())
            {
                self.emit(Op::Jump(merge_block), eb.span);
            }
        }

        // Continue in merge block
        self.switch_block(merge_block);
        Ok(())
    }

    fn lower_for(
        &mut self,
        binder: usize,
        block: &hir::Block,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
    ) -> Result<(), Error> {
        let body_block = self.new_block();
        let continue_block = self.new_block();
        let exit_block = self.new_block();

        // Emit ForEnter in current block (sequence already on stack from ops)
        self.emit(Op::ForEnter(binder, body_block, exit_block), span);

        // Lower loop body with loop context
        self.push_loop(exit_block, continue_block, true);
        self.switch_block(body_block);
        for stmt in &block.statements {
            self.lower_statement(stmt, literal, hir)?;
        }
        // Body falls through to continue_block
        if !self.blocks[self.current_block]
            .last()
            .is_some_and(|i| i.op.terminal())
        {
            self.emit(Op::Jump(continue_block), block.span);
        }
        self.pop_loop()?;

        // Continue block: ForNext
        self.switch_block(continue_block);
        self.emit(Op::ForNext(binder, body_block, exit_block), span);

        // Continue in exit block
        self.switch_block(exit_block);
        Ok(())
    }

    fn lower_while(
        &mut self,
        block: &hir::Block,
        stmt_start: usize,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
    ) -> Result<(), Error> {
        let cond_block = self.new_block();
        let body_block = self.new_block();
        let exit_block = self.new_block();
        // The condition ops were already emitted into the current block to
        // leave one bool on the stack. Move them into the dedicated loop-head
        // block so every iteration re-evaluates them against current locals.
        let entry_block = self.current_block;
        let condition_ops: Vec<Inst> = self.blocks[entry_block].drain(stmt_start..).collect();
        self.emit(Op::Jump(cond_block), span);
        self.switch_block(cond_block);
        self.blocks[cond_block].extend(condition_ops);
        self.emit(Op::Branch(body_block, exit_block), span);
        self.push_loop(exit_block, cond_block, false);
        self.switch_block(body_block);
        for stmt in &block.statements {
            self.lower_statement(stmt, literal, hir)?;
        }
        if !self.blocks[self.current_block]
            .last()
            .is_some_and(|i| i.op.terminal())
        {
            self.emit(Op::Jump(cond_block), block.span);
        }
        self.pop_loop()?;
        self.switch_block(exit_block);
        Ok(())
    }

    fn lower_break(&mut self, span: Span) -> Result<(), Error> {
        let (exit_block, clear_iter) = {
            let ctx = self.current_loop()?;
            (ctx.exit_block, ctx.clear_iter_on_break)
        };
        if clear_iter {
            self.emit(Op::ClearIter, span);
        }
        self.emit(Op::Jump(exit_block), span);
        self.seal_current_block();
        Ok(())
    }

    fn lower_continue(&mut self, span: Span) -> Result<(), Error> {
        let continue_block = {
            let ctx = self.current_loop()?.continue_block;
            ctx
        };
        self.emit(Op::Jump(continue_block), span);
        self.seal_current_block();
        Ok(())
    }

    fn finalize(&mut self) {
        // Ensure all pending blocks are sealed
        let pending = self.pending_blocks.clone();
        for block_id in pending {
            if self.blocks[block_id]
                .last()
                .is_some_and(|i| i.op.terminal())
            {
                continue;
            }
            // Seal unreachable fallthrough blocks without fabricating a value.
            self.switch_block(block_id);
            self.emit(
                if self.result == Type::Unit {
                    Op::UnitReturn
                } else {
                    Op::Unreachable
                },
                self.span,
            );
        }
        // Ensure current block is sealed
        if !self.blocks[self.current_block]
            .last()
            .is_some_and(|i| i.op.terminal())
        {
            self.emit(
                if self.result == Type::Unit {
                    Op::UnitReturn
                } else {
                    Op::Unreachable
                },
                self.span,
            );
        }
    }

    fn build(self) -> (Vec<Type>, Type, Vec<Vec<Inst>>) {
        (self.params, self.result, self.blocks)
    }
}

impl Mir {
    pub(super) fn from_ops(m: Module<Inst>) -> Result<Self, Error> {
        let mut typed: Vec<_> = m
            .functions
            .iter()
            .map(|f| Function {
                params: f.params.clone(),
                result: f.result.clone(),
                blocks: f.blocks.iter().map(|_| Vec::new()).collect(),
            })
            .collect();
        verify(&m, |f, b, pc, inputs, ty| {
            let output = ty.map(|t| (inputs.start, t));
            typed[f].blocks[b].push(TypedInst {
                inst: m.functions[f].blocks[b][pc].clone(),
                inputs,
                output,
            });
        })?;
        Ok(Mir(Module {
            entry: m.entry,
            constants: m.constants,
            functions: typed,
        }))
    }
}
