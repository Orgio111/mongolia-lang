//! Compact, nonrecursive nominal layout descriptions shared by HIR and the wire verifier.
use super::{error, Error, Span, Type};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Scalar {
    Int,
    Float,
    Bool,
    Text,
}
impl Scalar {
    pub const ALL: [Self; 4] = [Self::Int, Self::Float, Self::Bool, Self::Text];
    pub fn ty(self) -> Type {
        match self {
            Self::Int => Type::I64,
            Self::Float => Type::F64,
            Self::Bool => Type::Bool,
            Self::Text => Type::String,
        }
    }
    pub fn for_type(t: &Type) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.ty() == *t)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataType {
    pub declaration: u16,
    pub scalar: Scalar,
    pub sum: bool,
}
impl DataType {
    pub fn word(self) -> usize {
        usize::from(self.declaration) * 8 + (self.scalar as usize) * 2 + usize::from(self.sum)
    }
    pub fn decode(word: usize) -> Option<Self> {
        Some(Self {
            declaration: u16::try_from(word / 8).ok()?,
            scalar: Scalar::ALL[(word / 2) % 4],
            sum: word % 2 == 1,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DataOp {
    Record,
    First,
    Second,
    Payload,
    Tag,
}
impl DataOp {
    pub fn decode(n: usize) -> Option<Self> {
        [
            Self::Record,
            Self::First,
            Self::Second,
            Self::Payload,
            Self::Tag,
        ]
        .get(n)
        .copied()
    }
    pub fn result(self, layout: DataType, arg: &Type, span: Span) -> Result<Type, Error> {
        let scalar = layout.scalar.ty();
        let nominal = Type::Data(layout);
        match self {
            Self::Record if !layout.sum && *arg == scalar => Ok(nominal),
            Self::First | Self::Second if layout.sum && *arg == scalar => Ok(nominal),
            Self::Payload if *arg == nominal => Ok(scalar),
            Self::Tag if layout.sum && *arg == nominal => Ok(Type::I64),
            _ => Err(error(span, "E_TYPE", "nominal layout or payload mismatch")),
        }
    }
}
