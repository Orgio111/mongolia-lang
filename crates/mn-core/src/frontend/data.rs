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
    /// Number of fields in a record. Sum types retain `1` for their common payload.
    pub fields: u8,
}
impl DataType {
    const FIELD_SHIFT: usize = 19;
    const FIELD_MASK: usize = 0xff;

    pub fn word(self) -> usize {
        let fields = usize::from(self.fields.saturating_sub(1));
        usize::from(self.declaration) * 8
            + (self.scalar as usize) * 2
            + usize::from(self.sum)
            + (fields << Self::FIELD_SHIFT)
    }
    pub fn decode(word: usize) -> Option<Self> {
        if word >> (Self::FIELD_SHIFT + 8) != 0 {
            return None;
        }
        let fields = ((word >> Self::FIELD_SHIFT) & Self::FIELD_MASK) + 1;
        if fields > super::MAX_NOMINAL_FIELDS {
            return None;
        }
        let low = word & 7;
        let base = (1usize << Self::FIELD_SHIFT) - 1;
        Some(Self {
            declaration: u16::try_from((word & base) / 8).ok()?,
            scalar: Scalar::ALL[low / 2],
            sum: low % 2 == 1,
            fields: u8::try_from(fields).ok()?,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataOp {
    Record,
    First,
    Second,
    Payload,
    Tag,
    Field(u8),
}
impl DataOp {
    pub fn id(self) -> usize {
        match self {
            Self::Record => 0,
            Self::First => 1,
            Self::Second => 2,
            Self::Payload => 3,
            Self::Tag => 4,
            Self::Field(index) => 5 + usize::from(index),
        }
    }
    pub fn decode(n: usize) -> Option<Self> {
        Some(match n {
            0 => Self::Record,
            1 => Self::First,
            2 => Self::Second,
            3 => Self::Payload,
            4 => Self::Tag,
            n => Self::Field(u8::try_from(n.checked_sub(5)?).ok()?),
        })
    }
    pub fn arity(self, layout: DataType) -> usize {
        match self {
            Self::Record => usize::from(layout.fields),
            _ => 1,
        }
    }
    pub fn result(self, layout: DataType, args: &[Type], span: Span) -> Result<Type, Error> {
        let scalar = layout.scalar.ty();
        let nominal = Type::Data(layout);
        let one_scalar = args.len() == 1 && args[0] == scalar;
        let one_nominal = args.len() == 1 && args[0] == nominal;
        match self {
            Self::Record
                if !layout.sum
                    && args.len() == usize::from(layout.fields)
                    && args.iter().all(|arg| *arg == scalar) =>
            {
                Ok(nominal)
            }
            Self::First | Self::Second if layout.sum && one_scalar => Ok(nominal),
            Self::Payload if one_nominal && (layout.sum || layout.fields == 1) => Ok(scalar),
            Self::Tag if layout.sum && one_nominal => Ok(Type::I64),
            Self::Field(index)
                if !layout.sum
                    && one_nominal
                    && usize::from(index) < usize::from(layout.fields) =>
            {
                Ok(scalar)
            }
            _ => Err(error(span, "E_TYPE", "nominal layout or payload mismatch")),
        }
    }
}
