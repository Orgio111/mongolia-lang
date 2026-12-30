use super::lexer::reserved;
use super::{
    error, lex, Builtin, Error, Expr, ExprKind, Function, Program, Span, Stmt, Token, TokenKind,
    Type,
};
struct Parser {
    substitution: Option<Vec<(String, Type)>>,
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    nodes: usize,
    comptime: super::ComptimeEnv,
    local_shadow: Vec<String>,
}

impl Parser {
    fn current(&self) -> &Token {
        &self.tokens[self.pos]
    }
    fn bump(&mut self) -> Token {
        let token = &mut self.tokens[self.pos];
        let t = if self.substitution.is_some() {
            token.clone()
        } else {
            Token {
                kind: std::mem::replace(&mut token.kind, TokenKind::Eof),
                span: token.span,
            }
        };
        if t.kind != TokenKind::Eof {
            self.pos += 1;
        }
        t
    }
    fn fail(&self, message: &str) -> Error {
        error(self.current().span, "E_PARSE", message)
    }
    fn symbol(&mut self, c: char) -> bool {
        if self.current().kind == TokenKind::Symbol(c) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> Result<(), Error> {
        if self.symbol(c) {
            Ok(())
        } else {
            Err(self.fail(&format!("expected '{c}'")))
        }
    }
    fn word(&mut self, word: &str) -> bool {
        if matches!(&self.current().kind, TokenKind::Word(s) if s == word) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn ident(&mut self) -> Result<String, Error> {
        let t = self.bump();
        if let TokenKind::Word(s) = t.kind {
            if !reserved(&s) {
                return Ok(s);
            }
        }
        Err(error(t.span, "E_PARSE", "expected identifier"))
    }
    fn path_segment(&mut self) -> Result<String, Error> {
        let t = self.bump();
        if let TokenKind::Word(s) = t.kind {
            // `std::string::byte_at` etc.: `string` is reserved as a type
            // keyword but is a valid module segment in a full builtin path.
            if !reserved(&s) || s == "string" {
                return Ok(s);
            }
        }
        Err(error(t.span, "E_PARSE", "expected identifier"))
    }
    fn ty(&mut self) -> Result<Type, Error> {
        let token = self.bump();
        if let TokenKind::Word(name) = &token.kind {
            if let Some((_, ty)) = self
                .substitution
                .as_ref()
                .and_then(|parameters| parameters.iter().find(|(parameter, _)| parameter == name))
            {
                return Ok(ty.clone());
            }
        }
        match token.kind {
            TokenKind::Word(s) => match s.as_str() {
                "i8" => Ok(Type::I8),
                "i16" => Ok(Type::I16),
                "i32" => Ok(Type::I32),
                "i64" => Ok(Type::I64),
                "u8" => Ok(Type::U8),
                "u16" => Ok(Type::U16),
                "u32" => Ok(Type::U32),
                "u64" => Ok(Type::U64),
                "f16" => Ok(Type::F16),
                "f32" => Ok(Type::F32),
                "f64" => Ok(Type::F64),
                "bf16" => Ok(Type::BF16),
                "bool" => Ok(Type::Bool),
                "string" => Ok(Type::String),
                "BitSlice" => Ok(Type::VectorU8),
                "Allocator" => Ok(Type::Allocator),
                "f8_e4m3" => Ok(Type::F8E4M3),
                "i4" => Ok(Type::I4),
                "trit" => Ok(Type::Trit),
                "Channel" => {
                    let close_ch = if self.symbol('[') {
                        ']'
                    } else {
                        self.expect('<')?;
                        '>'
                    };
                    if !self.word("i64") {
                        return Err(self.fail("Channel requires i64 element type"));
                    }
                    self.expect(close_ch)?;
                    Ok(Type::ChannelI64)
                }
                "SIMD" => {
                    let close_ch = if self.symbol('[') {
                        ']'
                    } else {
                        self.expect('<')?;
                        '>'
                    };
                    if !self.word("f64") {
                        return Err(self.fail("SIMD requires f64 element type"));
                    }
                    self.expect(',')?;
                    let lanes = self.comptime_usize(2, 16, "E_SHAPE")?;
                    if !matches!(lanes, 2 | 4 | 8 | 16) {
                        return Err(error(
                            token.span,
                            "E_SHAPE",
                            "SIMD lane count must be 2, 4, 8, or 16",
                        ));
                    }
                    self.expect(close_ch)?;
                    Ok(Type::Simd(lanes))
                }
                "Array" | "Vec" | "Map" | "Set" | "Option" | "Result" => {
                    let close_ch = if self.symbol('[') {
                        ']'
                    } else {
                        self.expect('<')?;
                        '>'
                    };
                    let is_str_map = s == "Map" && self.word("string");
                    let is_vec_u8 = s == "Vec" && self.word("u8");
                    if !is_str_map && !is_vec_u8 && !self.word("i64") {
                        return Err(self.fail("expected i64 element type"));
                    }
                    let ty = match s.as_str() {
                        "Array" => {
                            self.expect(',')?;
                            let n = self.comptime_usize(0, super::COLLECTION_LIMIT, "E_PARSE")?;
                            Type::Array(n)
                        }
                        "Vec" if is_vec_u8 => Type::VectorU8,
                        "Vec" => Type::VectorI64,
                        "Set" => Type::SetI64,
                        "Option" => Type::OptionI64,
                        _ if is_str_map => {
                            self.expect(',')?;
                            if !self.word("i64") {
                                return Err(self.fail("expected i64 value type"));
                            }
                            Type::MapStrI64
                        }
                        _ => {
                            self.expect(',')?;
                            if !self.word("i64") {
                                return Err(self.fail("expected i64 element type"));
                            }
                            if s == "Map" {
                                Type::MapI64
                            } else {
                                Type::ResultI64
                            }
                        }
                    };
                    self.expect(close_ch)?;
                    Ok(ty)
                }
                "Tensor" => {
                    let bracket = self.symbol('[');
                    if !bracket {
                        self.expect('<')?;
                    }
                    let elem = if self.word("f64") {
                        0u8
                    } else if self.word("bf16") {
                        1
                    } else if self.word("f16") {
                        2
                    } else {
                        return Err(self.fail("tensors require f64, bf16 or f16 elements"));
                    };
                    self.expect(',')?;
                    if bracket {
                        if self.symbol(']') {
                            if elem != 0 {
                                return Err(self.fail("dynamic tensors require f64 elements"));
                            }
                            return Ok(Type::TensorDyn);
                        }
                        let m = self.dimension()?;
                        self.expect(',')?;
                        let n = self.dimension()?;
                        self.expect(']')?;
                        return Ok(match elem {
                            1 => Type::TensorBF16(m, n),
                            2 => Type::TensorFP16(m, n),
                            _ => Type::Tensor(m, n),
                        });
                    }
                    if self.symbol(']') {
                        // TensorDyn: runtime-shaped tensor (rank <= 4). f64 only.
                        if elem != 0 {
                            return Err(self.fail("dynamic tensors require f64 elements"));
                        }
                        self.expect('>')?;
                        return Ok(Type::TensorDyn);
                    }
                    self.expect('[')?;
                    if self.symbol(']') {
                        if elem != 0 {
                            return Err(self.fail("dynamic tensors require f64 elements"));
                        }
                        // Tensor<f64,[]> spelling of TensorDyn.
                        self.expect('>')?;
                        return Ok(Type::TensorDyn);
                    }
                    let m = self.dimension()?;
                    self.expect(',')?;
                    let n = self.dimension()?;
                    self.expect(']')?;
                    self.expect('>')?;
                    Ok(match elem {
                        1 => Type::TensorBF16(m, n),
                        2 => Type::TensorFP16(m, n),
                        _ => Type::Tensor(m, n),
                    })
                }
                _ if self.current().kind == TokenKind::Symbol('<')
                    || self.current().kind == TokenKind::Symbol(':') =>
                {
                    let mut name = s;
                    while self.symbol(':') {
                        self.expect(':')?;
                        name.push_str("::");
                        name.push_str(&self.ident()?);
                    }
                    self.expect('<')?;
                    let t = self.bump();
                    let scalar = match &t.kind {
                        TokenKind::Word(n) => match n.as_str() {
                            "i64" => Some(super::Scalar::Int),
                            "f64" => Some(super::Scalar::Float),
                            "bool" => Some(super::Scalar::Bool),
                            "string" => Some(super::Scalar::Text),
                            _ => self
                                .substitution
                                .as_ref()
                                .and_then(|parameters| {
                                    parameters.iter().find(|(parameter, _)| parameter == n)
                                })
                                .and_then(|(_, v)| super::Scalar::for_type(v)),
                        },
                        _ => None,
                    }
                    .ok_or_else(|| error(t.span, "E_TYPE", "nominal payload must be a scalar"))?;
                    self.expect('>')?;
                    Ok(Type::Named(name, scalar))
                }
                _ => Err(error(token.span, "E_TYPE", "unsupported type")),
            },
            TokenKind::Symbol('(') => {
                self.expect(')')?;
                Ok(Type::Unit)
            }
            _ => Err(error(token.span, "E_TYPE", "expected type")),
        }
    }
    #[inline(never)]
    fn parse_const_atom(&mut self) -> Result<Expr, Error> {
        let tok = self.bump();
        let start = tok.span.start;
        let kind = match tok.kind {
            TokenKind::Number(s) if !s.contains('.') => {
                let v = s
                    .parse::<i64>()
                    .map_err(|_| error(tok.span, "E_NUMBER", "invalid integer literal"))?;
                ExprKind::Int(v)
            }
            TokenKind::Symbol('(') => {
                let inner = self.parse_const_add()?;
                self.expect(')')?;
                return Ok(inner);
            }
            TokenKind::Symbol('-') => ExprKind::Neg(Box::new(self.parse_const_atom()?)),
            TokenKind::Word(name) if !reserved(&name) => {
                if self.symbol('(') {
                    let mut args = Vec::new();
                    if !self.symbol(')') {
                        loop {
                            args.push(self.parse_const_add()?);
                            if self.symbol(')') {
                                break;
                            }
                            self.expect(',')?;
                        }
                    }
                    ExprKind::Call(name, args)
                } else {
                    ExprKind::Var(name)
                }
            }
            _ => {
                return Err(error(
                    tok.span,
                    "E_COMPTIME",
                    "expected compile-time integer expression",
                ))
            }
        };
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Ok(Expr {
            kind,
            span: Span { start, end },
        })
    }
    #[inline(never)]
    fn parse_const_mul(&mut self) -> Result<Expr, Error> {
        let mut left = self.parse_const_atom()?;
        while let TokenKind::Symbol(op @ ('*' | '/')) = self.current().kind {
            self.bump();
            let right = self.parse_const_atom()?;
            let span = Span {
                start: left.span.start,
                end: right.span.end,
            };
            left = Expr {
                kind: ExprKind::Binary(op, Box::new(left), Box::new(right)),
                span,
            };
        }
        Ok(left)
    }
    #[inline(never)]
    fn parse_const_add(&mut self) -> Result<Expr, Error> {
        let mut left = self.parse_const_mul()?;
        while let TokenKind::Symbol(op @ ('+' | '-')) = self.current().kind {
            self.bump();
            let right = self.parse_const_mul()?;
            let span = Span {
                start: left.span.start,
                end: right.span.end,
            };
            left = Expr {
                kind: ExprKind::Binary(op, Box::new(left), Box::new(right)),
                span,
            };
        }
        Ok(left)
    }
    #[inline(never)]
    fn comptime_usize(
        &mut self,
        min: usize,
        max: usize,
        range_code: &'static str,
    ) -> Result<usize, Error> {
        let expr = self.parse_const_add()?;
        let val = self.comptime.eval_i64(&expr)?;
        let n = usize::try_from(val).map_err(|_| {
            error(
                expr.span,
                range_code,
                format!("dimension must be an integer in {min}..={max}"),
            )
        })?;
        if n < min || n > max {
            return Err(error(
                expr.span,
                range_code,
                format!("dimension must be an integer in {min}..={max}"),
            ));
        }
        Ok(n)
    }
    fn dimension(&mut self) -> Result<usize, Error> {
        self.comptime_usize(1, 1_000_000, "E_SHAPE")
            .map_err(|mut e| {
                if e.code == "E_COMPTIME" && e.detail.starts_with("non-comptime identifier") {
                    e.code = "E_SHAPE";
                }
                e
            })
    }
    #[inline(never)]
    fn parse_contracts(&mut self) -> Result<super::Contracts, Error> {
        let mut contracts = super::Contracts::default();
        loop {
            let is_req = self.word("requires");
            let is_ens = !is_req && self.word("ensures");
            if !is_req && !is_ens {
                break;
            }
            loop {
                let cond = self.expr(0)?;
                if is_req {
                    contracts.requires.push(cond);
                } else {
                    contracts.ensures.push(cond);
                }
                if !self.symbol(',') {
                    break;
                }
            }
        }
        Ok(contracts)
    }
    fn function(&mut self) -> Result<Function, Error> {
        let start = self.current().span.start;
        if !self.word("fn") {
            return Err(self.fail("expected fn or функц"));
        }
        let name = self.ident()?;
        self.body(start, name)
    }
    fn body(&mut self, start: usize, name: String) -> Result<Function, Error> {
        self.expect('(')?;
        let mut params = Vec::new();
        if !self.symbol(')') {
            loop {
                let p = self.ident()?;
                self.expect(':')?;
                let t = self.ty()?;
                params.push((p, t));
                if self.symbol(')') {
                    break;
                }
                self.expect(',')?;
            }
        }
        let result = if self.current().kind == TokenKind::Arrow {
            self.bump();
            self.ty()?
        } else {
            Type::Unit
        };
        let contracts = self.parse_contracts()?;
        let saved_shadow = std::mem::take(&mut self.local_shadow);
        let saved_comptime = self.comptime.vars.clone();
        for (p, _) in &params {
            self.local_shadow.push(p.clone());
        }
        let body = self.block()?;
        self.local_shadow = saved_shadow;
        self.comptime.vars = saved_comptime;
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Ok(Function {
            name,
            params,
            result,
            body,
            span: Span { start, end },
            meta: super::FunctionMeta {
                contracts,
                ..Default::default()
            },
        })
    }
    fn block(&mut self) -> Result<Vec<Stmt>, Error> {
        self.expect('{')?;
        let mut body = Vec::new();
        while !self.symbol('}') {
            if self.current().kind == TokenKind::Eof {
                return Err(self.fail("missing closing brace"));
            }
            if body.len() >= 100_000 {
                return Err(self.fail("statement limit exceeded"));
            }
            body.push(self.stmt()?);
        }
        Ok(body)
    }
    fn stmt(&mut self) -> Result<Stmt, Error> {
        self.nodes = 0;
        if self.word("for") {
            let start = self.tokens[self.pos - 1].span.start;
            let binder = self.ident()?;
            if !self.word("in") {
                return Err(self.fail("expected in"));
            }
            let seq = self.expr(0)?;
            self.expect('{')?;
            if self.callback_shape(&binder) {
                let mut callback = self.ident()?;
                while self.symbol(':') {
                    self.expect(':')?;
                    callback.push_str("::");
                    callback.push_str(&self.ident()?);
                }
                self.expect('(')?;
                if self.ident()? != binder {
                    return Err(self.fail("pass the iteration binding to the callback"));
                }
                self.expect(')')?;
                self.expect(';')?;
                self.expect('}')?;
                return Ok(Stmt::Each(seq, callback));
            }
            let body = self.block_after_open_brace()?;
            let end = self.tokens[self.pos.saturating_sub(1)].span.end;
            return Ok(Stmt::For {
                binder,
                sequence: seq,
                body,
                span: Span { start, end },
            });
        }
        if self.word("while") {
            let start = self.tokens[self.pos - 1].span.start;
            let condition = self.expr(0)?;
            self.expect('{')?;
            let body = self.block_after_open_brace()?;
            let end = self.tokens[self.pos.saturating_sub(1)].span.end;
            return Ok(Stmt::While {
                condition,
                body,
                span: Span { start, end },
            });
        }
        if self.word("if") {
            let start = self.tokens[self.pos - 1].span.start;
            let condition = self.expr(0)?;
            let then_body = self.block()?;
            let else_body = if self.word("else") {
                if self.current().kind == TokenKind::Word("if".into()) {
                    Some(vec![self.stmt()?])
                } else {
                    Some(self.block()?)
                }
            } else {
                None
            };
            let end = self.tokens[self.pos.saturating_sub(1)].span.end;
            return Ok(Stmt::If {
                condition,
                then_body,
                else_body,
                span: Span { start, end },
            });
        }
        if self.word("break") {
            let span = self.tokens[self.pos - 1].span;
            self.expect(';')?;
            return Ok(Stmt::Break(span));
        }
        if self.word("continue") {
            let span = self.tokens[self.pos - 1].span;
            self.expect(';')?;
            return Ok(Stmt::Continue(span));
        }
        if self.word("spawn") {
            let start = self.tokens[self.pos - 1].span.start;
            return self.parse_spawn_stmt(start);
        }
        let stmt = if self.current().kind == TokenKind::Symbol('@') {
            self.parse_placed_let()?
        } else if matches!(&self.current().kind, TokenKind::Word(w) if w == "comptime")
            && self
                .tokens
                .get(self.pos + 1)
                .is_some_and(|t| matches!(&t.kind, TokenKind::Word(w) if w == "let"))
        {
            self.bump(); // comptime
            self.bump(); // let
            let start = self.tokens[self.pos - 1].span.start;
            let name = self.ident()?;
            let ty = if self.symbol(':') {
                Some(self.ty()?)
            } else {
                None
            };
            self.expect('=')?;
            let x = self.expr(0)?;
            let val = self.comptime.eval_expr(&x)?;
            self.comptime.vars.insert(name.clone(), val.clone());
            self.local_shadow.push(name.clone());
            Stmt::Let(
                name,
                ty,
                val.into_expr(Span {
                    start,
                    end: x.span.end,
                }),
            )
        } else if self.word("let") {
            let placement = if self.current().kind == TokenKind::Symbol('@') {
                Some(self.parse_placement_tag()?)
            } else {
                None
            };
            let mutable = self.word("mut");
            let name = self.ident()?;
            let start = self.tokens[self.pos - 1].span.start;
            let ty = if self.symbol(':') {
                Some(self.ty()?)
            } else {
                None
            };
            self.expect('=')?;
            let x = self.expr(0)?;
            self.local_shadow.push(name.clone());
            if let Some(placement) = placement {
                let end = x.span.end;
                Stmt::PlacedLet {
                    mutable,
                    placement,
                    name,
                    ty,
                    expr: x,
                    span: Span { start, end },
                }
            } else if self.symbol('?') {
                Stmt::TryLet(name, ty, x)
            } else if mutable {
                Stmt::MutLet(name, ty, x)
            } else {
                Stmt::Let(name, ty, x)
            }
        } else if self.assign_ahead() {
            let name = self.ident()?;
            let span = self.tokens[self.pos - 1].span;
            self.expect('=')?;
            let x = self.expr(0)?;
            Stmt::Assign(name, x, span)
        } else if self.word("return") {
            Stmt::Return(if self.current().kind == TokenKind::Symbol(';') {
                None
            } else {
                Some(self.expr(0)?)
            })
        } else if self.word("print") {
            self.expect('(')?;
            let e = self.expr(0)?;
            self.expect(')')?;
            Stmt::Print(e)
        } else {
            let e = self.expr(0)?;
            if let ExprKind::Call(ref name, ref mut args) = e.kind.clone() {
                if name == "$pipe_print" && args.len() == 1 {
                    Stmt::Print(args.remove(0))
                } else {
                    Stmt::Expr(e)
                }
            } else {
                Stmt::Expr(e)
            }
        };
        self.expect(';')?;
        Ok(stmt)
    }
    // True when the statement starts with a non-reserved word followed by '='.
    fn assign_ahead(&self) -> bool {
        let Some(Token {
            kind: TokenKind::Word(name),
            ..
        }) = self.tokens.get(self.pos)
        else {
            return false;
        };
        !reserved(name)
            && matches!(
                self.tokens.get(self.pos + 1),
                Some(Token {
                    kind: TokenKind::Symbol('='),
                    ..
                })
            )
    }
    fn callback_shape(&self, binder: &str) -> bool {
        let mut i = self.pos;
        let Some(Token {
            kind: TokenKind::Word(callback),
            ..
        }) = self.tokens.get(i)
        else {
            return false;
        };
        if reserved(callback) {
            return false;
        }
        i += 1;
        while self
            .tokens
            .get(i)
            .is_some_and(|t| t.kind == TokenKind::Symbol(':'))
            && self
                .tokens
                .get(i + 1)
                .is_some_and(|t| t.kind == TokenKind::Symbol(':'))
            && self
                .tokens
                .get(i + 2)
                .is_some_and(|t| matches!(t.kind, TokenKind::Word(_)))
        {
            i += 3;
        }
        let Some(Token {
            kind: TokenKind::Word(argument),
            ..
        }) = self.tokens.get(i + 1)
        else {
            return false;
        };
        argument == binder
            && matches!(
                self.tokens.get(i),
                Some(Token {
                    kind: TokenKind::Symbol('('),
                    ..
                })
            )
            && matches!(
                self.tokens.get(i + 2),
                Some(Token {
                    kind: TokenKind::Symbol(')'),
                    ..
                })
            )
            && matches!(
                self.tokens.get(i + 3),
                Some(Token {
                    kind: TokenKind::Symbol(';'),
                    ..
                })
            )
    }
    // True when tokens after '<' look like a type-argument list closed by '>'.
    // Distinguishes generic `f<i64>(x)` from ordering `x < 0.0`.
    fn generic_args_ahead(&self) -> bool {
        fn type_token(t: Option<&Token>) -> bool {
            matches!(
                t.map(|t| &t.kind),
                Some(TokenKind::Word(s)) if matches!(s.as_str(), "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f16" | "f32" | "f64" | "bf16" | "bool" | "string" | "Tensor" | "Vec" | "Array" | "Map" | "Set" | "Option" | "Result")
            ) || matches!(t.map(|t| &t.kind), Some(TokenKind::Symbol('(')))
        }
        let mut i = self.pos + 1; // skip '<'
                                  // `f<,>` is a malformed generic call, not an ordering comparison.
        if matches!(
            self.tokens.get(i).map(|t| &t.kind),
            Some(TokenKind::Symbol(','))
        ) {
            return true;
        }
        if !type_token(self.tokens.get(i)) {
            return false;
        }
        while let Some(t) = self.tokens.get(i) {
            match &t.kind {
                TokenKind::Symbol('>') => return true,
                TokenKind::Symbol(',')
                | TokenKind::Symbol('<')
                | TokenKind::Symbol('[')
                | TokenKind::Symbol(']')
                | TokenKind::Symbol('(')
                | TokenKind::Symbol(')')
                | TokenKind::Symbol(':') => i += 1,
                TokenKind::Word(_) => i += 1,
                TokenKind::Number(_) => i += 1,
                _ => return false,
            }
            if i - self.pos > 64 {
                return false;
            }
        }
        false
    }
    fn block_after_open_brace(&mut self) -> Result<Vec<Stmt>, Error> {
        let mut body = Vec::new();
        while !self.symbol('}') {
            if self.current().kind == TokenKind::Eof {
                return Err(self.fail("missing closing brace"));
            }
            body.push(self.stmt()?);
        }
        Ok(body)
    }
    fn expr(&mut self, min: u8) -> Result<Expr, Error> {
        self.nodes += 1;
        if self.nodes > 256 {
            return Err(self.fail("expression exceeds 256 nodes"));
        }
        if self.depth >= 128 {
            return Err(self.fail("expression nesting exceeds 128"));
        }
        self.depth += 1;
        let result = self.expression(min);
        self.depth -= 1;
        result
    }
    // The opening parenthesis has already been consumed.
    fn arguments(&mut self) -> Result<Vec<Expr>, Error> {
        let mut args = Vec::new();
        if !self.symbol(')') {
            loop {
                args.push(self.expr(0)?);
                if self.symbol(')') {
                    break;
                }
                self.expect(',')?;
            }
        }
        Ok(args)
    }
    #[inline(never)]
    fn parse_match_bits(&mut self) -> Result<ExprKind, Error> {
        let scrutinee = self.expr(0)?;
        self.expect('{')?;
        let mut arms = Vec::new();
        while !self.symbol('}') {
            if self.current().kind == TokenKind::Eof {
                return Err(self.fail("missing closing brace in match_bits"));
            }
            let arm_start = self.current().span.start;
            let segments = if matches!(&self.current().kind, TokenKind::Word(w) if w == "_") {
                self.bump();
                None
            } else {
                self.expect('<')?;
                self.expect('<')?;
                let mut segs = Vec::new();
                while !(self.current().kind == TokenKind::Symbol('>')
                    && self
                        .tokens
                        .get(self.pos + 1)
                        .is_some_and(|tk| tk.kind == TokenKind::Symbol('>')))
                {
                    if self.current().kind == TokenKind::Eof {
                        return Err(self.fail("unclosed <<...>> bit pattern"));
                    }
                    let tok = self.bump();
                    match tok.kind {
                        TokenKind::Number(num) => {
                            let value = num
                                .parse::<i64>()
                                .map_err(|_| error(tok.span, "E_NUMBER", "invalid bit literal"))?;
                            self.expect(':')?;
                            let wtok = self.bump();
                            let TokenKind::Number(ws) = wtok.kind else {
                                return Err(error(wtok.span, "E_PARSE", "expected bit width"));
                            };
                            let bits = ws
                                .parse::<usize>()
                                .ok()
                                .filter(|b| (1..=63).contains(b))
                                .ok_or_else(|| {
                                    error(wtok.span, "E_PARSE", "bit width must be in 1..=63")
                                })?;
                            segs.push(super::BitSegment::Literal { value, bits });
                        }
                        TokenKind::Word(name) => {
                            self.expect(':')?;
                            if matches!(&self.current().kind, TokenKind::Word(w) if w == "bytes") {
                                self.bump();
                                segs.push(super::BitSegment::TailBytes { name });
                            } else {
                                let wtok = self.bump();
                                let TokenKind::Number(ws) = wtok.kind else {
                                    return Err(error(
                                        wtok.span,
                                        "E_PARSE",
                                        "expected bit width or bytes",
                                    ));
                                };
                                let bits = ws
                                    .parse::<usize>()
                                    .ok()
                                    .filter(|b| (1..=63).contains(b))
                                    .ok_or_else(|| {
                                        error(wtok.span, "E_PARSE", "bit width must be in 1..=63")
                                    })?;
                                segs.push(super::BitSegment::Bind { name, bits });
                            }
                        }
                        _ => {
                            return Err(error(tok.span, "E_PARSE", "expected bit pattern segment"))
                        }
                    }
                    if !self.symbol(',') {
                        break;
                    }
                }
                self.expect('>')?;
                self.expect('>')?;
                Some(segs)
            };
            self.expect('=')?;
            self.expect('>')?;
            let body = self.expr(0)?;
            let arm_end = body.span.end;
            arms.push(super::BitMatchArm {
                segments,
                body,
                span: Span {
                    start: arm_start,
                    end: arm_end,
                },
            });
            if !self.symbol(',') {
                self.expect('}')?;
                break;
            }
        }
        Ok(ExprKind::MatchBits(Box::new(scrutinee), arms))
    }
    #[inline(never)]
    fn parse_match_expr(&mut self) -> Result<ExprKind, Error> {
        let scrutinee = self.expr(0)?;
        self.expect('{')?;
        let is_value_match = matches!(
            self.current().kind,
            TokenKind::Word(ref w) if matches!(w.as_str(), "Some" | "None" | "Ok" | "Err")
        );
        if is_value_match {
            let mut arms = Vec::new();
            while !self.symbol('}') {
                if self.current().kind == TokenKind::Eof {
                    return Err(self.fail("missing closing brace in match"));
                }
                let a_start = self.current().span.start;
                let tag = self.ident()?;
                let pattern = match tag.as_str() {
                    "Some" => {
                        self.expect('(')?;
                        let bind = self.ident()?;
                        self.expect(')')?;
                        super::ValuePattern::Some(bind)
                    }
                    "None" => {
                        if self.symbol('(') {
                            self.expect(')')?;
                        }
                        super::ValuePattern::None
                    }
                    "Ok" => {
                        self.expect('(')?;
                        let bind = self.ident()?;
                        self.expect(')')?;
                        super::ValuePattern::Ok(bind)
                    }
                    "Err" => {
                        self.expect('(')?;
                        let bind = self.ident()?;
                        self.expect(')')?;
                        super::ValuePattern::Err(bind)
                    }
                    _ => return Err(self.fail("expected Some, None, Ok, or Err")),
                };
                self.expect('=')?;
                self.expect('>')?;
                let body = self.expr(0)?;
                let a_end = body.span.end;
                arms.push(super::MatchValueArm {
                    pattern,
                    body,
                    span: Span {
                        start: a_start,
                        end: a_end,
                    },
                });
                if !self.symbol(',') {
                    self.expect('}')?;
                    break;
                }
            }
            Ok(ExprKind::MatchValue(Box::new(scrutinee), arms))
        } else {
            let arm = |p: &mut Parser| -> Result<(String, String), Error> {
                let member = p.ident()?;
                p.expect('(')?;
                let binding = p.ident()?;
                p.expect(')')?;
                p.expect('=')?;
                p.expect('>')?;
                let mut handler = p.ident()?;
                while p.symbol(':') {
                    p.expect(':')?;
                    handler.push_str("::");
                    handler.push_str(&p.ident()?);
                }
                p.expect('(')?;
                let arg = p.ident()?;
                p.expect(')')?;
                if arg != binding {
                    return Err(p.fail("arm must pass its pattern binding"));
                }
                Ok((member, handler))
            };
            let mut arms = Vec::new();
            loop {
                if arms.len() >= 1000 {
                    return Err(self.fail("match arm limit exceeded"));
                }
                arms.push(arm(self)?);
                if self.symbol(',') {
                    if self.current().kind == TokenKind::Symbol('}') {
                        break;
                    }
                    continue;
                }
                break;
            }
            self.expect('}')?;
            Ok(ExprKind::Match(Box::new(scrutinee), arms))
        }
    }
    #[inline(never)]
    fn parse_placement_tag(&mut self) -> Result<super::Placement, Error> {
        let at_tok = self.bump();
        if at_tok.kind != TokenKind::Symbol('@') {
            return Err(error(at_tok.span, "E_PARSE", "expected '@'"));
        }
        let tok = self.bump();
        match &tok.kind {
            TokenKind::Word(w) => match w.as_str() {
                "stack" | "стек" => Ok(super::Placement::Stack),
                "arena" | "арена" => Ok(super::Placement::Arena),
                "heap" | "овоолго" => Ok(super::Placement::Heap),
                "gpu" | "гпу" => Ok(super::Placement::Gpu),
                "ram" | "рам" => Ok(super::Placement::Ram),
                _ => Err(error(
                    tok.span,
                    "E_ALLOCATOR",
                    format!("unknown memory placement '@{w}'"),
                )),
            },
            _ => Err(error(
                tok.span,
                "E_ALLOCATOR",
                "expected placement name after '@'",
            )),
        }
    }
    #[inline(never)]
    fn parse_placed_let(&mut self) -> Result<Stmt, Error> {
        let start = self.current().span.start;
        let placement = self.parse_placement_tag()?;
        if !self.word("let") {
            return Err(self.fail("expected 'let' or 'хувьсагч' after placement annotation"));
        }
        let mutable = self.word("mut");
        let name = self.ident()?;
        let ty = if self.symbol(':') {
            Some(self.ty()?)
        } else {
            None
        };
        self.expect('=')?;
        let expr = self.expr(0)?;
        self.local_shadow.push(name.clone());
        let end = expr.span.end;
        Ok(Stmt::PlacedLet {
            mutable,
            placement,
            name,
            ty,
            expr,
            span: Span { start, end },
        })
    }
    #[inline(never)]
    fn parse_spawn_stmt(&mut self, start: usize) -> Result<Stmt, Error> {
        let body = self.block()?;
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Ok(Stmt::Spawn {
            body,
            span: Span { start, end },
        })
    }
    #[inline(never)]
    fn parse_at_expr(&mut self) -> Result<ExprKind, Error> {
        let tok = self.bump();
        match &tok.kind {
            TokenKind::Word(w) if matches!(w.as_str(), "freeze" | "царцаах") => {
                self.expect('(')?;
                let inner = self.expr(0)?;
                self.expect(')')?;
                Ok(ExprKind::Builtin(Builtin::StopGrad, vec![inner]))
            }
            _ => Err(error(
                tok.span,
                "E_PARSE",
                "expected @freeze(expr) or @царцаах(expr)",
            )),
        }
    }
    #[inline(never)]
    fn parse_comptime_expr(&mut self) -> Result<ExprKind, Error> {
        let inner = if self.symbol('{') {
            let e = self.expr(0)?;
            self.expect('}')?;
            e
        } else {
            self.expect('(')?;
            let e = self.expr(0)?;
            self.expect(')')?;
            e
        };
        let val = self.comptime.eval_expr(&inner)?;
        Ok(val.into_expr(inner.span).kind)
    }
    fn expression(&mut self, min: u8) -> Result<Expr, Error> {
        let t = self.bump();
        let start = t.span.start;
        let kind = match t.kind {
            TokenKind::Number(s) => {
                if s.contains('.') {
                    let x = s
                        .parse::<f64>()
                        .map_err(|_| error(t.span, "E_NUMBER", "invalid float"))?;
                    if !x.is_finite() {
                        return Err(error(t.span, "E_NUMBER", "float literal out of range"));
                    }
                    ExprKind::Float(x)
                } else {
                    ExprKind::Int(
                        s.parse().map_err(|_| {
                            error(t.span, "E_NUMBER", "integer literal out of range")
                        })?,
                    )
                }
            }
            TokenKind::Str(s) => ExprKind::Str(s),
            TokenKind::Word(s) if s == "true" || s == "false" => ExprKind::Bool(s == "true"),
            TokenKind::Symbol('!') => ExprKind::Not(Box::new(self.expr(30)?)),
            TokenKind::Symbol('@') => self.parse_at_expr()?,
            TokenKind::Word(s) if s == "move" => ExprKind::Move(Box::new(self.expr(30)?)),
            TokenKind::Word(s)
                if matches!(
                    s.as_str(),
                    "i8" | "i16"
                        | "i32"
                        | "i64"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "f16"
                        | "f32"
                        | "f64"
                        | "bf16"
                        | "f8_e4m3"
                        | "i4"
                        | "trit"
                ) =>
            {
                self.expect('(')?;
                let x = self.expr(0)?;
                self.expect(')')?;
                let ty = match s.as_str() {
                    "i8" => Type::I8,
                    "i16" => Type::I16,
                    "i32" => Type::I32,
                    "i64" => Type::I64,
                    "u8" => Type::U8,
                    "u16" => Type::U16,
                    "u32" => Type::U32,
                    "u64" => Type::U64,
                    "f16" => Type::F16,
                    "f32" => Type::F32,
                    "bf16" => Type::BF16,
                    "f8_e4m3" => Type::F8E4M3,
                    "i4" => Type::I4,
                    "trit" => Type::Trit,
                    _ => Type::F64,
                };
                ExprKind::Cast(ty, Box::new(x))
            }
            TokenKind::Word(s) if s == "comptime" => self.parse_comptime_expr()?,
            TokenKind::Word(s) if s == "match_bits" => self.parse_match_bits()?,
            TokenKind::Word(s) if matches!(s.as_str(), "match" | "тохируулах") => {
                self.parse_match_expr()?
            }
            TokenKind::Word(mut s)
                if !reserved(&s)
                    || s == "grad"
                    || (s == "string" && self.current().kind == TokenKind::Symbol(':')) =>
            {
                while self.symbol(':') {
                    self.expect(':')?;
                    s.push_str("::");
                    s.push_str(&self.path_segment()?);
                }
                if self.current().kind == TokenKind::Symbol('<') && self.generic_args_ahead() {
                    self.bump();
                    let mut arguments = Vec::new();
                    loop {
                        let ty = self.ty()?;
                        arguments.push(
                            super::project::scalar(&ty)
                                .ok_or_else(|| self.fail("expected scalar type argument"))?,
                        );
                        if self.symbol('>') {
                            break;
                        }
                        self.expect(',')?;
                    }
                    s.push('#');
                    s.push_str(&arguments.join(","));
                }
                if self.symbol('(') {
                    let args = self.arguments()?;
                    if s == "Some" && args.len() == 1 {
                        ExprKind::Builtin(Builtin::SomeInt, args)
                    } else if s == "None" && args.is_empty() {
                        ExprKind::Builtin(Builtin::NoneInt, args)
                    } else if s == "Ok" && args.len() == 1 {
                        ExprKind::Builtin(Builtin::OkInt, args)
                    } else if s == "Err" && args.len() == 1 {
                        ExprKind::Builtin(Builtin::ErrInt, args)
                    } else if let Some(builtin) = Builtin::named(&s) {
                        ExprKind::Builtin(builtin, args)
                    } else if let Some(mode) =
                        super::AdMode::keyword(&s).filter(|_| self.symbol('('))
                    {
                        let [Expr {
                            kind: ExprKind::Var(target),
                            ..
                        }] = args.as_slice()
                        else {
                            return Err(error(t.span, "E_AD", "AD requires one named function"));
                        };
                        ExprKind::Call(mode.marker(target), self.arguments()?)
                    } else if s == "grad" {
                        return Err(error(t.span, "E_AD", "expected grad(function)(input)"));
                    } else {
                        ExprKind::Call(s, args)
                    }
                } else if s == "grad" {
                    return Err(error(t.span, "E_AD", "expected grad(function)(input)"));
                } else if s == "None" {
                    ExprKind::Builtin(Builtin::NoneInt, Vec::new())
                } else if !self.local_shadow.iter().any(|l| l == &s) {
                    if let Some(val) = self.comptime.vars.get(&s) {
                        val.clone().into_expr(t.span).kind
                    } else {
                        ExprKind::Var(s)
                    }
                } else {
                    ExprKind::Var(s)
                }
            }
            TokenKind::Symbol('-') => {
                if matches!(&self.current().kind, TokenKind::Number(s) if s.trim_start_matches('0') == "9223372036854775808")
                {
                    self.bump();
                    ExprKind::Int(i64::MIN)
                } else {
                    ExprKind::Neg(Box::new(self.expr(30)?))
                }
            }
            TokenKind::Symbol('(') => {
                let e = self.expr(0)?;
                self.expect(')')?;
                e.kind
            }
            TokenKind::Symbol('[') if self.current().kind != TokenKind::Symbol('[') => {
                let mut values = Vec::new();
                if !self.symbol(']') {
                    loop {
                        values.push(self.expr(0)?);
                        if self.symbol(']') {
                            break;
                        }
                        self.expect(',')?;
                    }
                }
                ExprKind::Builtin(super::Builtin::ArrayLiteral, values)
            }
            TokenKind::Symbol('[') => {
                let mut rows = Vec::new();
                loop {
                    self.expect('[')?;
                    let mut row = Vec::new();
                    row.push(self.expr(0)?);
                    while self.symbol(',') {
                        row.push(self.expr(0)?);
                    }
                    self.expect(']')?;
                    rows.push(row);
                    if self.symbol(']') {
                        break;
                    }
                    self.expect(',')?;
                }
                let width = rows[0].len();
                if rows.iter().any(|r| r.len() != width) {
                    return Err(error(
                        Span {
                            start,
                            end: self.tokens[self.pos - 1].span.end,
                        },
                        "E_SHAPE",
                        "ragged tensor literal",
                    ));
                }
                ExprKind::Tensor(rows)
            }
            _ => return Err(error(t.span, "E_PARSE", "expected expression")),
        };
        let mut left = Expr {
            kind,
            span: Span {
                start,
                end: self.tokens[self.pos.saturating_sub(1)].span.end,
            },
        };
        while self.symbol('.') {
            self.nodes += 1;
            if self.nodes > 128 {
                return Err(self.fail("field access depth exceeded"));
            }
            let field = self.ident()?;
            left = Expr {
                span: Span {
                    start: left.span.start,
                    end: self.tokens[self.pos - 1].span.end,
                },
                kind: ExprKind::Call(format!(".{field}"), vec![left]),
            };
        }
        loop {
            let mut two_char = false;
            fn kind_at(p: &Parser, i: usize) -> Option<&TokenKind> {
                p.tokens.get(i).map(|t| &t.kind)
            }
            if self.current().kind == TokenKind::Pipe {
                if 2 < min {
                    break;
                }
                self.bump();
                // Allow `x |> print` or `x |> print()` (and Mongolian `хэвлэх`/`хэвлэ`)
                let rhs = if self.word("print") {
                    let p_span = self.tokens[self.pos - 1].span;
                    if self.symbol('(') {
                        self.expect(')')?;
                    }
                    Expr {
                        kind: ExprKind::Call("$pipe_print".into(), Vec::new()),
                        span: p_span,
                    }
                } else {
                    self.expr(3)?
                };
                let span = Span {
                    start: left.span.start,
                    end: rhs.span.end,
                };
                left = match rhs.kind {
                    ExprKind::Call(name, mut args) => {
                        args.insert(0, left);
                        Expr {
                            kind: ExprKind::Call(name, args),
                            span,
                        }
                    }
                    ExprKind::Builtin(b, mut args) => {
                        args.insert(0, left);
                        Expr {
                            kind: ExprKind::Builtin(b, args),
                            span,
                        }
                    }
                    ExprKind::Var(name) => {
                        if let Some(b) = Builtin::named(&name) {
                            Expr {
                                kind: ExprKind::Builtin(b, vec![left]),
                                span,
                            }
                        } else {
                            Expr {
                                kind: ExprKind::Call(name, vec![left]),
                                span,
                            }
                        }
                    }
                    _ => {
                        return Err(error(
                            rhs.span,
                            "E_PARSE",
                            "right-hand side of |> must be a function call or identifier",
                        ))
                    }
                };
                continue;
            }
            let (op, prec) = match self.current().kind {
                TokenKind::Symbol(c @ ('+' | '-')) => (c, 10),
                TokenKind::Symbol('<')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('='))) =>
                {
                    two_char = true;
                    ('l', 5)
                }
                TokenKind::Symbol('<') => ('<', 5),
                TokenKind::Symbol('>')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('='))) =>
                {
                    two_char = true;
                    ('g', 5)
                }
                TokenKind::Symbol('>') => ('>', 5),
                TokenKind::Symbol('!')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('='))) =>
                {
                    two_char = true;
                    ('n', 5)
                }
                TokenKind::Symbol('=')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('='))) =>
                {
                    two_char = true;
                    ('=', 5)
                }
                TokenKind::Symbol('&')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('&'))) =>
                {
                    two_char = true;
                    ('&', 4)
                }
                TokenKind::Symbol('|')
                    if matches!(kind_at(self, self.pos + 1), Some(TokenKind::Symbol('|'))) =>
                {
                    two_char = true;
                    ('|', 3)
                }
                TokenKind::Symbol(c @ ('*' | '/' | '@')) => (c, 20),
                _ => break,
            };
            if prec < min {
                break;
            }
            self.bump();
            if two_char {
                self.bump();
            }
            let right = self.expr(prec + 1)?;
            let span = Span {
                start: left.span.start,
                end: right.span.end,
            };
            left = Expr {
                kind: ExprKind::Binary(op, Box::new(left), Box::new(right)),
                span,
            };
        }
        Ok(left)
    }
}
pub fn parse(source: &str) -> Result<Program, Error> {
    let tokens = lex(source)?;
    if extended(&tokens) {
        return super::project::single(tokens);
    }
    parse_tokens(tokens)
}

// Only the lexer constructs this stream, including its final EOF token.
pub(super) fn parse_tokens(tokens: Vec<Token>) -> Result<Program, Error> {
    let mut parser = Parser {
        substitution: None,
        tokens,
        pos: 0,
        depth: 0,
        nodes: 0,
        comptime: super::ComptimeEnv::default(),
        local_shadow: Vec::new(),
    };
    let mut program = Vec::new();
    while parser.current().kind != TokenKind::Eof {
        let (ad_attr, kernel_tile) = parser.parse_item_decorators()?;
        if parser.word("comptime") {
            if parser.word("let") {
                let name = parser.ident()?;
                if parser.symbol(':') {
                    let _ = parser.ty()?;
                }
                parser.expect('=')?;
                let expr = parser.expr(0)?;
                parser.expect(';')?;
                let val = parser.comptime.eval_expr(&expr)?;
                parser.comptime.vars.insert(name, val);
                continue;
            }
            let mut f = parser.function()?;
            f.meta.is_comptime = true;
            f.meta.ad_attr = ad_attr;
            f.meta.kernel_tile = kernel_tile;
            parser.comptime.fns.insert(f.name.clone(), f.clone());
            program.push(f);
            continue;
        }
        if parser.current().kind == TokenKind::Word("extern".into()) {
            let mut f = parser.parse_extern_fn()?;
            f.meta.ad_attr = ad_attr;
            f.meta.kernel_tile = kernel_tile;
            program.push(f);
            continue;
        }
        if parser.word("kernel") {
            let start = parser.tokens[parser.pos - 1].span.start;
            let _ = parser.word("fn");
            let name = parser.ident()?;
            let mut f = parser.body(start, name)?;
            f.meta.ad_attr = ad_attr;
            f.meta.kernel_tile = Some(kernel_tile.unwrap_or((16, 16)));
            program.push(f);
            continue;
        }
        let mut f = parser.function()?;
        f.meta.ad_attr = ad_attr;
        f.meta.kernel_tile = kernel_tile;
        program.push(f);
    }
    Ok(program)
}

type ItemDecorators = (Option<super::AdAttr>, Option<(usize, usize)>);

impl Parser {
    #[inline(never)]
    fn parse_item_decorators(&mut self) -> Result<ItemDecorators, Error> {
        let mut ad_attr = None;
        let mut kernel_tile = None;
        while self.symbol('@') {
            let tok = self.bump();
            match &tok.kind {
                TokenKind::Word(w) => match w.as_str() {
                    "grad" | "уламжлал" => ad_attr = Some(super::AdAttr::Grad),
                    "no_grad" | "уламжлалгүй" => ad_attr = Some(super::AdAttr::NoGrad),
                    "checkpoint" | "цэг_хадгалах" => {
                        ad_attr = Some(super::AdAttr::Checkpoint)
                    }
                    "freeze" | "царцаах" => ad_attr = Some(super::AdAttr::Freeze),
                    "tile" | "хавтан" => {
                        self.expect('(')?;
                        let m = self.comptime_usize(1, 1024, "E_SHAPE")?;
                        self.expect(',')?;
                        let n = self.comptime_usize(1, 1024, "E_SHAPE")?;
                        self.expect(')')?;
                        kernel_tile = Some((m, n));
                    }
                    _ => {
                        return Err(error(
                            tok.span,
                            "E_PARSE",
                            format!("unknown item decorator '@{w}'"),
                        ))
                    }
                },
                _ => {
                    return Err(error(
                        tok.span,
                        "E_PARSE",
                        "expected decorator name after '@'",
                    ))
                }
            }
        }
        Ok((ad_attr, kernel_tile))
    }
    #[inline(never)]
    fn parse_extern_fn(&mut self) -> Result<Function, Error> {
        let start = self.current().span.start;
        if !self.word("extern") {
            return Err(self.fail("expected extern or гадаад"));
        }
        let abi = match self.bump().kind {
            TokenKind::Str(s) => s,
            _ => return Err(self.fail("expected ABI string such as \"C\" after extern")),
        };
        if abi != "C" {
            return Err(error(
                self.current().span,
                "E_FFI",
                format!("unsupported extern ABI \"{abi}\"; only \"C\" is supported"),
            ));
        }
        if !self.word("fn") {
            return Err(self.fail("expected fn or функц after extern \"C\""));
        }
        let name = self.ident()?;
        self.expect('(')?;
        let mut params = Vec::new();
        if !self.symbol(')') {
            loop {
                let p = self.ident()?;
                self.expect(':')?;
                let t = self.ty()?;
                params.push((p, t));
                if self.symbol(')') {
                    break;
                }
                self.expect(',')?;
            }
        }
        let result = if self.current().kind == TokenKind::Arrow {
            self.bump();
            self.ty()?
        } else {
            Type::Unit
        };
        let contracts = self.parse_contracts()?;
        if self.symbol(';') {
            let end = self.tokens[self.pos.saturating_sub(1)].span.end;
            return Ok(Function {
                name,
                params,
                result,
                body: Vec::new(),
                span: Span { start, end },
                meta: super::FunctionMeta {
                    contracts,
                    abi: Some(abi),
                    is_extern_decl: true,
                    ..Default::default()
                },
            });
        }
        let saved_shadow = std::mem::take(&mut self.local_shadow);
        let saved_comptime = self.comptime.vars.clone();
        for (p, _) in &params {
            self.local_shadow.push(p.clone());
        }
        let body = self.block()?;
        self.local_shadow = saved_shadow;
        self.comptime.vars = saved_comptime;
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Ok(Function {
            name,
            params,
            result,
            body,
            span: Span { start, end },
            meta: super::FunctionMeta {
                contracts,
                abi: Some(abi),
                is_extern_decl: false,
                ..Default::default()
            },
        })
    }
}

/// Extract `import "py:..." [as alias];`, `import "rust:..." [as alias];`, or `import "c:..." [as alias];`
/// declarations from `.mn` source without failing on non-MN targets.
pub fn parse_foreign_imports(source: &str) -> Result<Vec<super::ForeignImport>, Error> {
    let tokens = lex(source)?;
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < tokens.len() {
        if matches!(&tokens[i].kind, TokenKind::Word(w) if w == "import") {
            if let TokenKind::Str(spec) = &tokens[i + 1].kind {
                let span = tokens[i].span;
                let (target, module) = spec.split_once(':').ok_or_else(|| {
                    error(
                        tokens[i + 1].span,
                        "E_FFI",
                        format!("foreign import \"{spec}\" must start with py:, rust:, or c:"),
                    )
                })?;
                if !matches!(target, "py" | "rust" | "c") || module.is_empty() {
                    return Err(error(
                        tokens[i + 1].span,
                        "E_FFI",
                        format!("unsupported foreign import target \"{spec}\""),
                    ));
                }
                let mut alias = module
                    .rsplit(['.', '/', ':'])
                    .next()
                    .unwrap_or(module)
                    .to_owned();
                let mut j = i + 2;
                if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Word(w)) if w == "as") {
                    if let Some(Token {
                        kind: TokenKind::Word(a),
                        ..
                    }) = tokens.get(j + 1)
                    {
                        alias = a.clone();
                        j += 2;
                    }
                }
                out.push(super::ForeignImport {
                    target: target.to_owned(),
                    module: module.to_owned(),
                    alias,
                    span,
                });
                i = j;
                continue;
            }
        }
        i += 1;
    }
    Ok(out)
}

#[cfg(test)]
#[path = "bench_tests.rs"]
mod bench_tests;

// Keep the original single-file path for monomorphic Phase 12 programs.
pub(super) fn extended(tokens: &[Token]) -> bool {
    tokens.windows(2).any(|p| matches!(&p[0].kind, TokenKind::Word(n) if matches!(n.as_str(),"pub"|"import"|"impl"|"trait"|"struct"|"enum"|"for"|"extern"))
       || (matches!(&p[0].kind,TokenKind::Word(n) if n=="module" || n=="модуль") && matches!(p[1].kind,TokenKind::Word(_)))
       || (matches!(&p[0].kind,TokenKind::Word(n) if n!="Tensor") && p[1].kind==TokenKind::Symbol('<'))
       || (p[0].kind==TokenKind::Symbol(':') && p[1].kind==TokenKind::Symbol(':')))
}
#[path = "items.rs"]
mod items;
pub(super) use items::parse_unit;
