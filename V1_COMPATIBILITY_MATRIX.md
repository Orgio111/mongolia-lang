# Compatibility disposition

| Surface | Qualification evidence | Proposed disposition |
|---|---|---|
| Bilingual scalar programs and rank-two tensors | Prior binary, 29-case differential corpus, docs examples | Candidate for freeze |
| Interpreter, optimized and unoptimized MNVM | 116 source-mode pairs; 96 serialized images | Recheck candidate and historical image fixtures |
| Generics, traits and modules | Five project fixtures in both diagnostic languages | Bounded language subset under review |
| AD and NN training | Numerical gradients and deterministic checkpoint replay | Experimental |
| LLVM/MLIR, GPU, OpenVINO, LSP | Earlier per-phase profiles | Experimental; target-specific gates |
| Offline package and inference drivers | Seven tests per driver | Experimental host tools |
| Public registry, distributed serving, compiler self-hosting | Open roadmap items | Deferred |
| Deprecations | No removal proposed in this qualification branch | None declared |

The stable feature set awaits maintainer ratification. Run older source fixtures through both execution modes before migration. Retain original source and lockfiles; regenerate derived bytecode in a separate build directory and compare outputs before replacing it.
