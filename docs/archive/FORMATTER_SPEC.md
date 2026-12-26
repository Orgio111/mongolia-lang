Collapse runs of two or more ASCII spaces between adjacent lexer tokens to one
when the gap contains only spaces. Preserve comments, literals, indentation after
line breaks and original keyword spelling. Malformed lexemes produce no edit.
Exposed as `mn fmt FILE` (rewrite in place via temp file + rename) and
`mn fmt FILE --check` (exit 1 when formatting differs). Malformed or oversized
(>1 MiB) source is rejected. Verified by `scripts/c17_toolchain.py` and LSP formatting.
