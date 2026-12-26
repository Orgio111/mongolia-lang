use super::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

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

        let base_fn_count = self.hir.functions.len();
        let mut functions = Vec::with_capacity(base_fn_count);
        let mut extra_functions: Vec<Function<Inst>> = Vec::new();
        for f in &self.hir.functions {
            let mut builder = CfgBuilder::new(f.params.clone(), f.result.clone(), f.span);
            if f.is_extern_decl {
                builder.emit(Op::Unreachable, f.span);
            } else {
                for stmt in &f.statements {
                    builder.lower_statement(
                        stmt,
                        &mut literal,
                        &self.hir,
                        base_fn_count,
                        &mut extra_functions,
                    )?;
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
        functions.extend(extra_functions);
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
    slot_types: HashMap<usize, Type>,
}

struct LoopContext {
    exit_block: usize,
    continue_block: usize,
    clear_iter_on_break: bool,
}

impl CfgBuilder {
    fn new(params: Vec<Type>, result: Type, span: Span) -> Self {
        let blocks = vec![Vec::new()]; // entry block 0
        let slot_types = params
            .iter()
            .cloned()
            .enumerate()
            .collect::<HashMap<_, _>>();
        Self {
            params,
            result,
            span,
            blocks,
            current_block: 0,
            loop_stack: Vec::new(),
            pending_blocks: Vec::new(),
            slot_types,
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
        base_fn_count: usize,
        extra_functions: &mut Vec<Function<Inst>>,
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
        let result_ty = stmt.ops.last().map(|n| n.ty.clone());
        match &stmt.end {
            hir::End::Each(id) => {
                self.emit(Op::Each(*id), end_span);
            }
            hir::End::TryBind(slot, ..) => {
                self.slot_types.insert(*slot, Type::I64);
                self.emit(Op::TryBindAt(*slot), end_span);
            }
            hir::End::Bind(slot, ..) => {
                if let Some(ty) = result_ty {
                    self.slot_types.insert(*slot, ty);
                }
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
                self.lower_if(
                    then_block,
                    else_block.as_deref(),
                    end_span,
                    literal,
                    hir,
                    base_fn_count,
                    extra_functions,
                )?;
            }
            hir::End::For { binder, block } => {
                self.slot_types.insert(*binder, Type::I64);
                self.lower_for(
                    *binder,
                    block.as_ref(),
                    end_span,
                    literal,
                    hir,
                    base_fn_count,
                    extra_functions,
                )?;
            }
            hir::End::While { block } => {
                self.lower_while(
                    block.as_ref(),
                    stmt_start_block,
                    end_span,
                    literal,
                    hir,
                    base_fn_count,
                    extra_functions,
                )?;
            }
            hir::End::Spawn { block } => {
                self.lower_spawn(block.as_ref(), literal, hir, base_fn_count, extra_functions)?;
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

    #[allow(clippy::too_many_arguments)]
    fn lower_if(
        &mut self,
        then_block: &hir::Block,
        else_block: Option<&hir::Block>,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
        base_fn_count: usize,
        extra_functions: &mut Vec<Function<Inst>>,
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
            self.lower_statement(stmt, literal, hir, base_fn_count, extra_functions)?;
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
                self.lower_statement(stmt, literal, hir, base_fn_count, extra_functions)?;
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

    #[allow(clippy::too_many_arguments)]
    fn lower_for(
        &mut self,
        binder: usize,
        block: &hir::Block,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
        base_fn_count: usize,
        extra_functions: &mut Vec<Function<Inst>>,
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
            self.lower_statement(stmt, literal, hir, base_fn_count, extra_functions)?;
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

    #[allow(clippy::too_many_arguments)]
    fn lower_while(
        &mut self,
        block: &hir::Block,
        stmt_start: usize,
        span: Span,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
        base_fn_count: usize,
        extra_functions: &mut Vec<Function<Inst>>,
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
            self.lower_statement(stmt, literal, hir, base_fn_count, extra_functions)?;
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

    fn lower_spawn(
        &mut self,
        block: &hir::Block,
        literal: &mut dyn FnMut(Literal) -> Op,
        hir: &hir::Module,
        base_fn_count: usize,
        extra_functions: &mut Vec<Function<Inst>>,
    ) -> Result<(), Error> {
        let mut defined = BTreeSet::new();
        let mut captured: BTreeMap<usize, bool> = BTreeMap::new();
        let mut mutated = BTreeSet::new();
        collect_spawn_slots(&block.statements, &mut defined, &mut captured, &mut mutated);
        // Remove slots that are defined inside the spawn block itself.
        for slot in &defined {
            captured.remove(slot);
            mutated.remove(slot);
        }
        let mut caps: Vec<(usize, bool, Type)> = Vec::with_capacity(captured.len());
        let mut child_params: Vec<Type> = Vec::with_capacity(captured.len());
        let mut slot_map: HashMap<usize, usize> = HashMap::new();
        let mut mutated_copies: Vec<(usize, usize)> = Vec::new();
        for (p_idx, (&orig_slot, &is_take)) in captured.iter().enumerate() {
            let ty = self
                .slot_types
                .get(&orig_slot)
                .cloned()
                .ok_or_else(|| invalid("missing captured slot type for spawn"))?;
            caps.push((orig_slot, is_take, ty.clone()));
            child_params.push(ty);
            if mutated.contains(&orig_slot) {
                let copy_slot = captured.len() + mutated_copies.len();
                mutated_copies.push((p_idx, copy_slot));
                slot_map.insert(orig_slot, copy_slot);
            } else {
                slot_map.insert(orig_slot, p_idx);
            }
        }
        let next_base = captured.len() + mutated_copies.len();
        for (i, &orig_slot) in defined.iter().enumerate() {
            slot_map.insert(orig_slot, next_base + i);
        }

        let remapped = remap_stmts(&block.statements, &slot_map);
        let child_id = base_fn_count + extra_functions.len();
        extra_functions.push(Function {
            params: Vec::new(),
            result: Type::Unit,
            blocks: Vec::new(),
        });
        let mut child_builder = CfgBuilder::new(child_params, Type::Unit, block.span);
        for (param_idx, copy_slot) in mutated_copies {
            let ty = child_builder.params[param_idx].clone();
            child_builder.slot_types.insert(copy_slot, ty);
            child_builder.emit(Op::Local(param_idx), block.span);
            child_builder.emit(Op::BindAt(copy_slot), block.span);
        }
        for stmt in &remapped {
            child_builder.lower_statement(stmt, literal, hir, base_fn_count, extra_functions)?;
        }
        child_builder.finalize();
        let (params, result, blocks) = child_builder.build();
        extra_functions[child_id - base_fn_count] = Function {
            params,
            result,
            blocks,
        };

        for (orig_slot, is_take, _) in caps {
            self.emit(
                if is_take {
                    Op::Take(orig_slot)
                } else {
                    Op::Local(orig_slot)
                },
                block.span,
            );
        }
        self.emit(Op::Spawn(child_id, 0), block.span);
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

fn collect_spawn_slots(
    stmts: &[hir::Statement],
    defined: &mut BTreeSet<usize>,
    captured: &mut BTreeMap<usize, bool>,
    mutated: &mut BTreeSet<usize>,
) {
    for stmt in stmts {
        for node in &stmt.ops {
            match node.op {
                hir::Op::Read(s) => {
                    captured.entry(s).or_insert(false);
                }
                hir::Op::Take(s) => {
                    captured.insert(s, true);
                }
                _ => {}
            }
        }
        match &stmt.end {
            hir::End::Bind(s, _) | hir::End::TryBind(s, _) => {
                defined.insert(*s);
            }
            hir::End::AssignTo(s) => {
                captured.entry(*s).or_insert(false);
                mutated.insert(*s);
            }
            hir::End::For { binder, block } => {
                defined.insert(*binder);
                collect_spawn_slots(&block.statements, defined, captured, mutated);
            }
            hir::End::If {
                then_block,
                else_block,
            } => {
                collect_spawn_slots(&then_block.statements, defined, captured, mutated);
                if let Some(eb) = else_block {
                    collect_spawn_slots(&eb.statements, defined, captured, mutated);
                }
            }
            hir::End::While { block } | hir::End::Spawn { block } => {
                collect_spawn_slots(&block.statements, defined, captured, mutated);
            }
            _ => {}
        }
    }
}

fn remap_op(op: &hir::Op, map: &HashMap<usize, usize>) -> hir::Op {
    match op {
        hir::Op::Int(v) => hir::Op::Int(*v),
        hir::Op::Float(v) => hir::Op::Float(*v),
        hir::Op::Bool(v) => hir::Op::Bool(*v),
        hir::Op::Str(v) => hir::Op::Str(v.clone()),
        hir::Op::Take(s) => hir::Op::Take(*map.get(s).unwrap_or(s)),
        hir::Op::Read(s) => hir::Op::Read(*map.get(s).unwrap_or(s)),
        hir::Op::Call(id) => hir::Op::Call(*id),
        hir::Op::Cast(t) => hir::Op::Cast(t.clone()),
        hir::Op::Neg => hir::Op::Neg,
        hir::Op::Not => hir::Op::Not,
        hir::Op::Binary(c) => hir::Op::Binary(*c),
        hir::Op::Case(a, b) => hir::Op::Case(*a, *b),
        hir::Op::Data(o, d, n) => hir::Op::Data(*o, *d, *n),
        hir::Op::Builtin(b, n) => hir::Op::Builtin(*b, *n),
        hir::Op::Tensor(r, c) => hir::Op::Tensor(*r, *c),
    }
}

fn remap_block(block: &hir::Block, map: &HashMap<usize, usize>) -> hir::Block {
    hir::Block {
        statements: remap_stmts(&block.statements, map),
        span: block.span,
    }
}

fn remap_stmts(stmts: &[hir::Statement], map: &HashMap<usize, usize>) -> Vec<hir::Statement> {
    stmts
        .iter()
        .map(|s| hir::Statement {
            ops: s
                .ops
                .iter()
                .map(|n| hir::Node {
                    op: remap_op(&n.op, map),
                    ty: n.ty.clone(),
                    span: n.span,
                })
                .collect(),
            end: match &s.end {
                hir::End::Each(id) => hir::End::Each(*id),
                hir::End::Bind(slot, ann) => {
                    hir::End::Bind(*map.get(slot).unwrap_or(slot), ann.clone())
                }
                hir::End::AssignTo(slot) => hir::End::AssignTo(*map.get(slot).unwrap_or(slot)),
                hir::End::TryBind(slot, ann) => {
                    hir::End::TryBind(*map.get(slot).unwrap_or(slot), ann.clone())
                }
                hir::End::If {
                    then_block,
                    else_block,
                } => hir::End::If {
                    then_block: Box::new(remap_block(then_block, map)),
                    else_block: else_block.as_deref().map(|b| Box::new(remap_block(b, map))),
                },
                hir::End::For { binder, block } => hir::End::For {
                    binder: *map.get(binder).unwrap_or(binder),
                    block: Box::new(remap_block(block, map)),
                },
                hir::End::While { block } => hir::End::While {
                    block: Box::new(remap_block(block, map)),
                },
                hir::End::Spawn { block } => hir::End::Spawn {
                    block: Box::new(remap_block(block, map)),
                },
                hir::End::Break => hir::End::Break,
                hir::End::Continue => hir::End::Continue,
                hir::End::Print => hir::End::Print,
                hir::End::Return(b) => hir::End::Return(*b),
                hir::End::Discard => hir::End::Discard,
            },
        })
        .collect()
}
