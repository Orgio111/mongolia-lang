//! Contextual differentiation operators and their shared type signatures.
use super::{error, Error, Span, Type};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdMode {
    Grad,
    Jvp,
    Vjp,
}

impl AdMode {
    pub(super) fn keyword(name: &str) -> Option<Self> {
        Some(match name {
            "grad" => Self::Grad,
            "jvp" | "шүргэгч" => Self::Jvp,
            "vjp" | "хосшүргэгч" => Self::Vjp,
            _ => return None,
        })
    }

    pub(super) fn marker(self, target: &str) -> String {
        let name = match self {
            Self::Grad => "grad",
            Self::Jvp => "jvp",
            Self::Vjp => "vjp",
        };
        format!("$ad:{name}:{target}")
    }

    pub(crate) fn split(name: &str) -> Option<(Self, &str)> {
        let (mode, target) = name.strip_prefix("$ad:")?.split_once(':')?;
        Some((Self::keyword(mode)?, target))
    }

    pub(crate) fn signature(
        self,
        input: &Type,
        output: &Type,
        span: Span,
    ) -> Result<(Vec<Type>, Type), Error> {
        if !matches!(input, Type::F64 | Type::Tensor(..))
            || !matches!(output, Type::F64 | Type::Tensor(..))
        {
            return Err(error(
                span,
                "E_AD",
                "AD requires real scalar or tensor types",
            ));
        }
        Ok(match self {
            Self::Grad if output != &Type::F64 => {
                return Err(error(
                    span,
                    "E_AD",
                    "grad requires scalar output; use vjp with a seed",
                ));
            }
            Self::Grad => (vec![input.clone()], input.clone()),
            Self::Jvp => (vec![input.clone(), input.clone()], output.clone()),
            Self::Vjp => (vec![input.clone(), output.clone()], input.clone()),
        })
    }
}
