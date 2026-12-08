# Differential execution evidence

| Comparison | Actual outcome | Evidence in verification/phase13 |
|---|---|---|
| Recovered parent / candidate, old bilingual programs and errors | 42 inputs × two diagnostic languages × check/run, 168 exact comparisons of exit, stdout and stderr | cmd-16.log |
| Candidate reference / unoptimized and optimized VM | 100 source-mode comparisons on 25 inputs; 80 standalone images executed | cmd-17.log |
| Parent and candidate readers and writers | 88 fresh cross-version executions on successful legacy fixtures. Unoptimized and optimized legacy image bytes agreed between writers. The parent rejected an MNBC 2 extension image. | wire-compat.log |
| Exact matrix oracle | 64 compatible and 32 incompatible inputs tested through debug and release VM CLIs, 192 invocations | cmd-18.log |
| Five project fixtures | Positive and negative multi-file, trait, cycle, visibility, collection, string and tensor programs exercised in both diagnostic languages | cmd-15.log |
| New-language unit corpus | Nominal and numeric programs, sequence folds for lengths 0–31, early returns and both enum handlers compared across AST and decoded raw/optimized VM images | cmd-08.log |

A separate HIR test compares equivalent English and Mongolian nominal programs. Source byte offsets can differ with Unicode spelling. The oracle compares canonical HIR and language results; byte-for-byte agreement of debug offsets is required only for the same input source.
