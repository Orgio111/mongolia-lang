# Roadmap after qualification

1. Before an RC, restore pinned Rust, close the SBOM and phase prerequisite gates, verify each supported native runner and agree the exact scope with maintainers. Repeat the audit on the final candidate SHA.
2. For v1.x, retain patch-level conformance, publish advisories, run compatibility fixtures on every supported platform and track performance on controlled hosts. Admit compatible std additions with bilingual documentation and deprecation coverage.
3. For v2 research, prototype Wasm/web deployment, then mobile or embedded execution with explicit platform budgets. Evaluate adaptive execution only against a pinned portable baseline. Add hardware families one at a time with real-device correctness tests. Begin self-hosting with individual standard library modules; a compiler bootstrap needs independently reproduced stage-1 and stage-2 artifacts.
