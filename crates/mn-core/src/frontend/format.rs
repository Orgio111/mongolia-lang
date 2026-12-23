//! Lossless dual-script (Mongolian Cyrillic <-> English) formatter preserving comments and spans.
use super::lexer::{lex, to_en_keyword, to_mn_keyword, TokenKind};
use super::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptTarget {
    Preserve,
    ToMn,
    ToEn,
}

/// Formats `.mn` source while preserving comments, strings, user identifiers, and line layout.
/// When `target` is `ToMn` or `ToEn`, translates every bilingual keyword token losslessly.
pub fn format_source(source: &str, target: ScriptTarget) -> Result<String, Error> {
    let tokens = lex(source)?;
    let mut out = String::with_capacity(source.len() + 64);
    let mut cursor = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind == TokenKind::Eof {
            break;
        }
        // Preserve leading whitespace / comments verbatim, collapsing multi-space horizontal gaps.
        let gap = &source[cursor..tok.span.start];
        if idx > 0 && gap.len() > 1 && gap.bytes().all(|b| b == b' ') {
            out.push(' ');
        } else {
            out.push_str(gap);
        }

        let raw = &source[tok.span.start..tok.span.end];
        if let TokenKind::Word(canon) = &tok.kind {
            let translated = match target {
                ScriptTarget::Preserve => None,
                ScriptTarget::ToMn => to_mn_keyword(canon),
                ScriptTarget::ToEn => to_en_keyword(raw),
            };
            if let Some(word) = translated {
                out.push_str(word);
            } else {
                out.push_str(raw);
            }
        } else {
            out.push_str(raw);
        }
        cursor = tok.span.end;
    }
    out.push_str(&source[cursor..]);
    Ok(out)
}
