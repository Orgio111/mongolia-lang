//! Source locations, checked language types, and owned syntax nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub span: Span,
    pub code: &'static str,
    pub detail: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    F32,
    F64,
    BF16,
    Bool,
    String,
    Unit,
    Named(String, super::Scalar),
    Data(super::DataType),
    Array(usize),
    VectorI64,
    VectorU8,
    MapI64,
    MapStrI64,
    SetI64,
    OptionI64,
    ResultI64,
    Tensor(usize, usize),
    /// Static rank-2 BF16 tensor.
    TensorBF16(usize, usize),
    /// Static rank-2 FP16 tensor.
    TensorFP16(usize, usize),
    /// N02/N03: runtime-shaped tensor. Type system does not pin rank or
    /// dimensions; shape is checked at runtime (E_SHAPE). Rank <= 4,
    /// elements <= MAX_ELEMENTS, enforced by the runtime allocator.
    TensorDyn,
    /// Explicit memory allocator handle (std::mem::stack/arena/heap/gpu/ram).
    Allocator,
    /// FP8 (1 sign, 4 exponent bias-7, 3 mantissa) quantized scalar.
    F8E4M3,
    /// Signed 4-bit integer quantized scalar (-8..=7).
    I4,
    /// Balanced ternary scalar (-1, 0, +1).
    Trit,
    /// Fixed-lane SIMD f64 vector (2, 4, 8, or 16 lanes).
    Simd(usize),
    /// Bounded thread-safe i64 channel for structured concurrency.
    ChannelI64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Placement {
    #[default]
    Default,
    Stack,
    Arena,
    Heap,
    Gpu,
    Ram,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdAttr {
    Grad,
    NoGrad,
    Checkpoint,
    Freeze,
}
#[derive(Clone, Debug, Default)]
pub struct Contracts {
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
}
#[derive(Clone, Debug, Default)]
pub struct FunctionMeta {
    pub contracts: Contracts,
    pub abi: Option<String>,
    pub is_extern_decl: bool,
    pub is_comptime: bool,
    pub kernel_tile: Option<(usize, usize)>,
    pub ad_attr: Option<AdAttr>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignImport {
    pub target: String,
    pub module: String,
    pub alias: String,
    pub span: Span,
}
pub type Program = Vec<Function>;
#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<(String, Type)>,
    pub result: Type,
    pub body: Vec<Stmt>,
    pub span: Span,
    pub meta: FunctionMeta,
}
#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum ValuePattern {
    Some(String),
    None,
    Ok(String),
    Err(String),
}
#[derive(Clone, Debug)]
pub struct MatchValueArm {
    pub pattern: ValuePattern,
    pub body: Expr,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum BitSegment {
    Literal { value: i64, bits: usize },
    Bind { name: String, bits: usize },
    TailBytes { name: String },
}
#[derive(Clone, Debug)]
pub struct BitMatchArm {
    pub segments: Option<Vec<BitSegment>>, // None = wildcard `_`
    pub body: Expr,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Var(String),
    Move(Box<Expr>),
    Call(String, Vec<Expr>),
    Binary(char, Box<Expr>, Box<Expr>),
    Cast(Type, Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Match(Box<Expr>, Vec<(String, String)>),
    MatchValue(Box<Expr>, Vec<MatchValueArm>),
    MatchBits(Box<Expr>, Vec<BitMatchArm>),
    Data(super::DataOp, super::DataType, Vec<Expr>),
    Builtin(super::Builtin, Vec<Expr>),
    Tensor(Vec<Vec<Expr>>),
}
#[derive(Clone, Debug)]
pub enum Stmt {
    Each(Expr, String),
    Let(String, Option<Type>, Expr),
    MutLet(String, Option<Type>, Expr),
    PlacedLet {
        mutable: bool,
        placement: Placement,
        name: String,
        ty: Option<Type>,
        expr: Expr,
        span: Span,
    },
    Assign(String, Expr, Span),
    TryLet(String, Option<Type>, Expr),
    If {
        condition: Expr,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },
    For {
        binder: String,
        sequence: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    While {
        condition: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    Return(Option<Expr>),
    Print(Expr),
    Expr(Expr),
    Spawn {
        body: Vec<Stmt>,
        span: Span,
    },
}
