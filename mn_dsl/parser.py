"""Bilingual English/Mongolian `.mn` DSL lexer & parser for OMNI-PEB configs.

Faithful to `mongolia-lang` lexical invariants:
- NFC normalization on identifiers and keywords before lookup.
- Exact half-open byte spans into the original UTF-8 source.
- Canonical English/Mongolian keyword table matching `crates/mn-core/src/frontend/lexer.rs`.
- Rejects identifiers mixing Latin and Cyrillic characters.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

from omni_peb.config import OmniPebConfig

CANONICAL_KEYWORDS: Dict[str, str] = {
    "функц": "fn",
    "хувьсагч": "let",
    "өөрчлөгдөх": "mut",
    "тогтмол": "const",
    "хэрэв": "if",
    "үгүйбол": "else",
    "давтах": "loop",
    "зуур": "while",
    "бүр": "for",
    "дотор": "in",
    "буцаах": "return",
    "зогсох": "break",
    "үргэлжлэх": "continue",
    "бүтэц": "struct",
    "тоочилт": "enum",
    "шинж": "trait",
    "хэрэгжүүлэх": "impl",
    "импорт": "import",
    "шилжүүлэх": "move",
    "нийтийн": "pub",
    "үнэн": "true",
    "худал": "false",
    "хэвлэх": "print",
    "Тензор": "Tensor",
    "уламжлал": "grad",
    "бодит16": "f16",
    "бодит32": "f32",
    "бодит64": "f64",
    "бф16": "bf16",
    "бүхэл8": "i8",
    "бүхэл16": "i16",
    "бүхэл32": "i32",
    "бүхэл64": "i64",
    "бүхэл8у": "u8",
    "бүхэл16у": "u16",
    "бүхэл32у": "u32",
    "бүхэл64у": "u64",
    "логик": "bool",
    "мөр": "string",
    "модуль": "module",
    "гэж": "as",
    "тааруулах": "match",
}

_CONFUSABLE_MAP: Dict[str, str] = {
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X",
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x",
}


def _confusable_skeleton(name: str) -> str:
    return "".join(_CONFUSABLE_MAP.get(ch, ch) for ch in name)


# Canonical bilingual config field aliases mapping to OmniPebConfig fields
FIELD_ALIASES: Dict[str, str] = {
    "name": "name",
    "нэр": "name",
    "d_model": "d_model",
    "загварын_хэмжээ": "d_model",
    "n_layers": "n_layers",
    "давхаргын_тоо": "n_layers",
    "n_heads": "n_heads",
    "толгойн_тоо": "n_heads",
    "n_kv_heads": "n_kv_heads",
    "кв_толгой": "n_kv_heads",
    "n_experts": "n_experts",
    "шинжээчийн_тоо": "n_experts",
    "top_k": "top_k",
    "идэвхтэй_тоо": "top_k",
    "expert_dim": "expert_dim",
    "шинжээчийн_хэмжээ": "expert_dim",
    "peb_levels": "peb_levels",
    "тархины_түвшин": "peb_levels",
    "peb_steps": "peb_steps",
    "тэнцвэрийн_алхам": "peb_steps",
    "k_max": "k_max",
    "давталтын_дээд": "k_max",
    "use_bitnet": "use_bitnet",
    "битнет_ашиглах": "use_bitnet",
    "flow_dim": "flow_dim",
    "урсгалын_хэмжээ": "flow_dim",
    "fast_weight_dim": "fast_weight_dim",
    "түргэн_ой_хэмжээ": "fast_weight_dim",
}


class MnDslError(ValueError):
    """Error raised on invalid `.mn` syntax, script mixing, or config values."""


@dataclass(frozen=True)
class MnToken:
    kind: str  # WORD, NUMBER, STRING, SYMBOL, EOF
    value: str
    byte_start: int
    byte_end: int


def _is_latin(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("LATIN" in unicodedata.name(ch, ""))


def _is_cyrillic(ch: str) -> bool:
    cp = ord(ch)
    return (0x0400 <= cp <= 0x052F) or ("CYRILLIC" in unicodedata.name(ch, ""))


def _check_no_mixed_scripts(ident: str, byte_start: int, byte_end: int) -> None:
    has_lat = False
    has_cyr = False
    for ch in ident:
        if _is_latin(ch):
            has_lat = True
        elif _is_cyrillic(ch):
            has_cyr = True
        if has_lat and has_cyr:
            raise MnDslError(
                f"Mixed Latin/Cyrillic identifier '{ident}' forbidden at bytes {byte_start}..{byte_end}"
            )


def _is_ident_start(ch: str) -> bool:
    return ch == "_" or ch.isalpha()


def _is_ident_cont(ch: str) -> bool:
    return ch == "_" or ch.isalnum() or unicodedata.category(ch).startswith("M")


def lex_mn(source: str) -> List[MnToken]:
    """Tokenizes bilingual `.mn` source while preserving exact UTF-8 byte spans."""
    raw_bytes = source.encode("utf-8")
    if len(raw_bytes) > 1024 * 1024:
        raise MnDslError("Source exceeds 1 MiB limit")

    # Map char index -> UTF-8 byte offset
    char_offsets: List[int] = []
    pos = 0
    for ch in source:
        char_offsets.append(pos)
        pos += len(ch.encode("utf-8"))
    char_offsets.append(pos)

    tokens: List[MnToken] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        # Line comments
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # String literal (supporting standard escapes)
        if ch == '"':
            start = i
            i += 1
            buf: List[str] = []
            while i < n and source[i] != '"':
                if source[i] == "\\":
                    i += 1
                    if i >= n:
                        raise MnDslError(
                            f"Unterminated escape sequence at byte {char_offsets[i - 1]}"
                        )
                    esc = source[i]
                    esc_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
                    if esc not in esc_map:
                        raise MnDslError(
                            f"Invalid string escape '\\{esc}' at byte {char_offsets[i - 1]}"
                        )
                    buf.append(esc_map[esc])
                else:
                    buf.append(source[i])
                i += 1
            if i >= n:
                raise MnDslError(f"Unclosed string literal at byte {char_offsets[start]}")
            i += 1
            tokens.append(MnToken("STRING", "".join(buf), char_offsets[start], char_offsets[i]))
            continue
        # Number literal
        if ch.isdigit() or (ch == "-" and i + 1 < n and source[i + 1].isdigit()):
            start = i
            i += 1
            dots = 0
            while i < n and (source[i].isdigit() or source[i] == "."):
                if source[i] == ".":
                    dots += 1
                    if dots > 1:
                        raise MnDslError(
                            f"Malformed number literal at byte {char_offsets[start]}"
                        )
                i += 1
            num_str = source[start:i]
            if num_str.endswith(".") or num_str == "-.":
                raise MnDslError(
                    f"Malformed number literal '{num_str}' at byte {char_offsets[start]}"
                )
            tokens.append(MnToken("NUMBER", num_str, char_offsets[start], char_offsets[i]))
            continue
        # Word / Keyword / Identifier (NFC-normalized)
        if _is_ident_start(ch):
            start = i
            i += 1
            while i < n and _is_ident_cont(source[i]):
                i += 1
            raw_word = source[start:i]
            norm_word = unicodedata.normalize("NFC", raw_word)
            b_start, b_end = char_offsets[start], char_offsets[i]
            canon = CANONICAL_KEYWORDS.get(norm_word, norm_word)
            if norm_word not in CANONICAL_KEYWORDS:
                _check_no_mixed_scripts(norm_word, b_start, b_end)
            tokens.append(MnToken("WORD", canon, b_start, b_end))
            continue
        # Single-char symbol
        if ch in "{}()[]:;,=<>@":
            tokens.append(MnToken("SYMBOL", ch, char_offsets[i], char_offsets[i + 1]))
            i += 1
            continue
        raise MnDslError(f"Unexpected character {ch!r} at byte {char_offsets[i]}")

    tokens.append(MnToken("EOF", "", char_offsets[n], char_offsets[n]))
    return tokens


def parse_mn_config(source: str) -> Tuple[Dict[str, Union[int, float, bool, str]], OmniPebConfig]:
    """Parses a bilingual `.mn` `let` declaration block into canonical dict + `OmniPebConfig`."""
    tokens = lex_mn(source)
    idx = 0
    fields: Dict[str, Union[int, float, bool, str]] = {}
    seen_skeletons: Dict[str, str] = {}

    def peek() -> MnToken:
        return tokens[idx]

    def expect(kind: str, val: str | None = None) -> MnToken:
        nonlocal idx
        tok = tokens[idx]
        if tok.kind != kind or (val is not None and tok.value != val):
            raise MnDslError(
                f"Expected {kind}({val}) got {tok.kind}({tok.value!r}) at byte {tok.byte_start}"
            )
        idx += 1
        return tok

    while peek().kind != "EOF":
        tok = peek()
        if tok.kind == "WORD" and tok.value in ("fn", "struct"):
            # Accept optional enclosing `fn main() { ... }` wrapper
            expect("WORD")
            expect("WORD")  # name
            if peek().kind == "SYMBOL" and peek().value == "(":
                expect("SYMBOL", "(")
                expect("SYMBOL", ")")
            expect("SYMBOL", "{")
            continue
        if tok.kind == "SYMBOL" and tok.value == "}":
            expect("SYMBOL", "}")
            continue
        if tok.kind == "WORD" and tok.value == "let":
            expect("WORD", "let")
            name_tok = expect("WORD")
            skel = _confusable_skeleton(name_tok.value)
            prev_name = seen_skeletons.get(skel)
            if prev_name is not None and prev_name != name_tok.value:
                raise MnDslError(
                    f"Confusable identifier '{name_tok.value}' conflicts with '{prev_name}' at byte {name_tok.byte_start}"
                )
            seen_skeletons[skel] = name_tok.value
            canon_field = FIELD_ALIASES.get(name_tok.value, name_tok.value)
            # Optional type annotation `: i64` / `: бодит64` / `: Tensor<...>`
            if peek().kind == "SYMBOL" and peek().value == ":":
                expect("SYMBOL", ":")
                expect("WORD")
                if peek().kind == "SYMBOL" and peek().value == "<":
                    depth = 0
                    while peek().kind != "EOF":
                        t = tokens[idx]
                        idx += 1
                        if t.kind == "SYMBOL" and t.value == "<":
                            depth += 1
                        elif t.kind == "SYMBOL" and t.value == ">":
                            depth -= 1
                            if depth == 0:
                                break
            expect("SYMBOL", "=")
            val_tok = peek()
            if val_tok.kind == "NUMBER":
                idx += 1
                parsed_val: Union[int, float, bool, str] = (
                    float(val_tok.value) if "." in val_tok.value else int(val_tok.value)
                )
            elif val_tok.kind == "STRING":
                idx += 1
                parsed_val = val_tok.value
            elif val_tok.kind == "WORD" and val_tok.value in ("true", "false"):
                idx += 1
                parsed_val = val_tok.value == "true"
            else:
                raise MnDslError(
                    f"Unsupported config value {val_tok.value!r} at byte {val_tok.byte_start}"
                )
            expect("SYMBOL", ";")
            fields[canon_field] = parsed_val
            continue
        raise MnDslError(f"Unexpected token {tok.kind}({tok.value!r}) at byte {tok.byte_start}")

    valid_keys = set(OmniPebConfig.__dataclass_fields__.keys())
    cfg_kwargs = {k: v for k, v in fields.items() if k in valid_keys}
    return fields, OmniPebConfig(**cfg_kwargs)


def load_mn_config(path: str | Path) -> Tuple[Dict[str, Union[int, float, bool, str]], OmniPebConfig]:
    text = Path(path).read_text(encoding="utf-8")
    return parse_mn_config(text)
