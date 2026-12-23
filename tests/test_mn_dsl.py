"""Tests for bilingual English/Mongolian `mn_dsl` parser and OmniPebModel construction."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mn_dsl.parser import MnDslError, lex_mn, load_mn_config, parse_mn_config
from omni_peb.model import OmniPebModel
from omni_peb.syncslot import encode_syncslot

EXAMPLES = Path(__file__).resolve().parent.parent / "mn_dsl" / "examples"


def test_english_and_mongolian_canonical_equivalence():
    f_en, cfg_en = load_mn_config(EXAMPLES / "omni_nano.mn")
    f_mn, cfg_mn = load_mn_config(EXAMPLES / "omni_nano_mn.mn")
    assert f_en == f_mn
    assert cfg_en == cfg_mn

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


def test_mixed_latin_cyrillic_identifier_rejected():
    with pytest.raises(MnDslError, match="Mixed Latin/Cyrillic"):
        parse_mn_config("let aбc: i64 = 1;")
