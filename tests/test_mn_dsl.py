"""Tests for bilingual English/Mongolian `mn_dsl` parser and OmniPebModel construction."""

from __future__ import annotations

from pathlib import Path
import unittest

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

try:
    import torch
    from omni_peb.model import OmniPebModel
    from omni_peb.syncslot import encode_syncslot
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    OmniPebModel = None  # type: ignore[assignment]
    encode_syncslot = None  # type: ignore[assignment]
    HAS_TORCH = False

from mn_dsl.parser import MnDslError, lex_mn, load_mn_config, parse_mn_config

EXAMPLES = Path(__file__).resolve().parent.parent / "mn_dsl" / "examples"


def test_english_and_mongolian_canonical_equivalence():
    f_en, cfg_en = load_mn_config(EXAMPLES / "omni_nano.mn")
    f_mn, cfg_mn = load_mn_config(EXAMPLES / "omni_nano_mn.mn")
    assert f_en == f_mn
    assert cfg_en == cfg_mn

    if HAS_TORCH:
        model = OmniPebModel(cfg_mn)
        slots = torch.from_numpy(encode_syncslot(b"fn dsl_ok() {}").astype("int64")).unsqueeze(0)
        out = model(slots, k_max=1, peb_steps=1)
        assert torch.isfinite(out["logits"]).all()


def test_nfc_normalization_and_byte_spans():
    # NFD 'é' should normalize identically to NFC 'é'
    src_nfd = 'let cafe\u0301: i64 = 7;'
    src_nfc = 'let caf\u00e9: i64 = 7;'
    f1, _ = parse_mn_config(src_nfd)
    f2, _ = parse_mn_config(src_nfc)
    assert f1 == f2

    # Byte spans refer strictly to the original UTF-8 source
    src_mn = "функц main() { хувьсагч нэр: мөр = \"аб\"; }"
    toks = lex_mn(src_mn)
    raw = src_mn.encode("utf-8")
    assert raw[toks[0].byte_start : toks[0].byte_end].decode("utf-8") == "функц"


def _assert_raises_dsl(substr: str, src: str) -> None:
    try:
        parse_mn_config(src)
    except MnDslError as exc:
        assert substr in str(exc), f"expected {substr!r} in {exc!r}"
        return
    raise AssertionError(f"expected MnDslError({substr!r}) for {src!r}")


def test_mixed_latin_cyrillic_identifier_rejected():
    _assert_raises_dsl("Mixed Latin/Cyrillic", "let aбc: i64 = 1;")


def test_mn_dsl_keywords_escapes_malformed_numbers_and_confusables():
    src = 'модуль test; функц main() { хувьсагч нэр: мөр = "a\\nb\\"c\\\\"; }'
    toks = lex_mn(src)
    assert toks[0].value == "module"
    assert any(t.kind == "STRING" and t.value == 'a\nb"c\\' for t in toks)

    _assert_raises_dsl("Malformed number", "let x: f64 = 1.2.3;")
    _assert_raises_dsl("Malformed number", "let x: f64 = 1.;")
    _assert_raises_dsl("Confusable identifier", "let A: i64 = 1; let \u0410: i64 = 2;")
    # Extra canonical keywords from Rust lexer
    k_toks = lex_mn("давтах зуур бүр дотор зогсох үргэлжлэх тоочилт шинж хэрэгжүүлэх импорт шилжүүлэх нийтийн гэж тааруулах")
    vals = [t.value for t in k_toks[:-1]]
    assert vals == [
        "loop", "while", "for", "in", "break", "continue",
        "enum", "trait", "impl", "import", "move", "pub", "as", "match",
    ]


class MnDslUnitTests(unittest.TestCase):
    def test_canonical_equivalence(self):
        test_english_and_mongolian_canonical_equivalence()

    def test_nfc_and_spans(self):
        test_nfc_normalization_and_byte_spans()

    def test_mixed_scripts(self):
        test_mixed_latin_cyrillic_identifier_rejected()

    def test_keywords_and_errors(self):
        test_mn_dsl_keywords_escapes_malformed_numbers_and_confusables()
