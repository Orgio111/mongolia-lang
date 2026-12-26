# Local registry directory profile

A version-only dependency resolves to `registry/NAME/VERSION/mn.toml` and `src/lib.mn` under consuming project. Identity mismatches, missing entries, symlinked entries, and unsafe source trees are errors. C16 reads unpacked directories offline only and records manifest/source hashes in `mn.lock`. Archive import, authenticated index, network fetching, signatures, yanking, and publishing remain open. A public registry requires ownership policy, key lifecycle, immutable release policy, and release review.
