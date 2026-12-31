//! One bilingual frontend. Spans index the original UTF-8 bytes.
pub const MAX_SOURCE_BYTES: usize = 1_048_576;
pub const MAX_NOMINAL_FIELDS: usize = 16;
pub const MAX_GENERIC_PARAMETERS: usize = 2;

mod ad;
pub(crate) use ad::AdMode;
mod ast;
mod data;
pub use data::{DataOp, DataType, Scalar};
mod builtin;
pub use builtin::{Builtin, COLLECTION_LIMIT};
mod comptime;
pub use comptime::{ComptimeEnv, ComptimeVal};
mod format;
pub use format::{format_source, ScriptTarget};
mod lexer;
mod nominal;
mod parser;
pub mod project;
pub use ast::*;
pub use lexer::{lex, lex_bytes, to_en_keyword, to_mn_keyword, Token, TokenKind};
pub use parser::{parse, parse_foreign_imports};

fn error(span: Span, code: &'static str, detail: impl Into<String>) -> Error {
    Error {
        span,
        code,
        detail: detail.into(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bilingual() {
        assert_eq!(
            lex("функц хувьсагч буцаах хэвлэх үнэн")
                .unwrap()
                .iter()
                .map(|t| t.kind.clone())
                .collect::<Vec<_>>(),
            lex("fn let return print true")
                .unwrap()
                .iter()
                .map(|t| t.kind.clone())
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn unicode_spans() {
        let s = "функц жин() {}";
        for t in lex(s).unwrap() {
            assert!(s.get(t.span.start..t.span.end).is_some());
        }
    }
    #[test]
    fn confusable_collision() {
        assert_eq!(lex("A А").unwrap_err().code, "E_CONFUSABLE");
    }
    #[test]
    fn nfc() {
        assert_eq!(
            lex("cafe\u{301}").unwrap()[0].kind,
            TokenKind::Word("café".into())
        );
    }
    #[test]
    fn mixed_identifier_rejected() {
        assert_eq!(lex("aА").unwrap_err().code, "E_SCRIPT");
    }
    #[test]
    fn malformed() {
        for s in [
            "fn main( {",
            "fn main() { let x = [[1.0],[2.0,3.0]]; }",
            "/*",
            "fn main() { print(1) }",
        ] {
            assert!(parse(s).is_err());
        }
    }
    #[test]
    fn precedence() {
        let p = parse("fn main() { print(1 + 2 * 3); }").unwrap();
        assert!(matches!(
            &p[0].body[0],
            Stmt::Print(Expr {
                kind: ExprKind::Binary('+', _, right),
                ..
            }) if matches!(right.kind, ExprKind::Binary('*', _, _))
        ));
    }
    #[test]
    fn type_and_call() {
        assert!(parse("fn add(a: i64,b: i64)->i64 { return a+b; } функц main() { хувьсагч жин: Тензор<бодит64,[2,2]> = [[1.0,2.0],[3.0,4.0]]; хэвлэх(add(1,2)); }").is_ok());
    }
    #[test]
    fn depth_limit() {
        let s = format!(
            "fn main() {{ print({}1{}); }}",
            "(".repeat(200),
            ")".repeat(200)
        );
        assert!(parse(&s).is_err());
    }
}
