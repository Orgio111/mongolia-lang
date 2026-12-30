# C02 Execution Plan — Language Semantics

**Status:** COMPLETED / ACCEPTED FOR BOUNDED SUBSET
**Depends on:** C01 local bounded baseline
**Verification:** branch `security-remediation-20261209`, HEAD `6d900212632096c6d5134ef5f5fce5fd30c4d76e`; C02 implementation and bounded qualification are committed

## 1. Objective

Extend the current bounded language semantics in a small, reviewable step. Preserve all existing v0.1-compatible behavior and bilingual alias equivalence. Start with control-flow and function-execution semantics instead of attempting the entire universal compiler roadmap.

C02 must not silently turn reserved syntax into partially defined behavior. Every accepted construct needs a normative rule, checker behavior, reference-runtime behavior, MNVM behavior where supported, diagnostics, and regression evidence.

## 2. Implemented scope

### Accepted C02 implementation scope

1. General block/control-flow representation needed for approved constructs.
2. A narrowly specified conditional statement form.
3. A narrowly specified loop form with explicit bounds or termination rules.
4. `break`, `continue`, and `return` control-flow validation if the chosen syntax requires them.
5. Direct recursive function calls and complete return-path checking; function values and closures remain deferred.
6. English/Mongolian aliases for every accepted keyword.
7. Reference-interpreter tests first, then MNVM/MNBC differential tests for the same subset.

### Out of scope

- Mutable bindings and assignment semantics.
- Ownership, borrowing, lifetimes, aliasing, or Rust-equivalent memory safety.
- Full arbitrary structs, enums, ADTs, pattern matching, and trait objects.
- Package resolver, registry, install scripts, and external dependencies.
- GPU execution, OpenVINO expansion, JIT, async, threads, and cross-platform native work.
- General N-dimensional tensors or higher-order AD.
- Unbounded parser recursion or removal of existing resource limits.

## 3. Specification gate

Completed by `C02_SEMANTIC_AMENDMENT.md` before source edits. The amendment and canonical grammar/spec updates define:

- Accepted syntax and bilingual aliases.
- Evaluation order and side-effect order.
- Scope creation and destruction.
- Reachability and unreachable statements.
- Loop entry, iteration, `break`, `continue`, and termination behavior.
- Recursive call depth and fuel accounting.
- Return behavior for every function result type.
- Error behavior for invalid conditions and exhausted budgets.
- Whether function values/closures are deferred or included.
- Exact source-span and diagnostic categories.

The amendment is the implementation contract for this authorized slice. Unsupported future syntax remains rejected.

## 4. Executed implementation sequence

1. **AST/parser:** Add only approved nodes; keep parser nesting/entry budgets.
2. **Checker:** Validate condition types, branch result compatibility, loop control targets, return paths, recursion signatures, and resource accounting.
3. **Reference runtime:** Implement deterministic evaluation with fresh frames, existing limits, buffered output, and controlled diagnostics.
4. **MIR/MNVM:** Lower the same bounded constructs; verify branch targets, stack/register types, frames, fuel, and return behavior.
5. **CLI diagnostics:** Add English and Mongolian messages through the existing diagnostic path.
6. **Differential tests:** Compare reference runtime and MNVM on valid and invalid programs.
7. **Documentation:** Update only the canonical spec/grammar and current status evidence.

## 5. Acceptance tests and executed evidence

C02 acceptance tests were executed. Results:

- `cargo check --locked -p mn-core` — PASS.
- `cargo test --locked -p mn-core --test c02 -- --nocapture` — PASS, 7 passed, 0 failed.
- `cargo test --locked -p mn-core` — PASS, including 52 unit tests, 3 ignored, and all integration/doc tests.
- `cargo build --workspace --locked` — PASS.
- `cargo build --workspace --release --locked` — PASS.
- `cargo test --workspace --locked` — PASS.
- `cargo clippy --workspace --all-targets --locked -- -D warnings` — PASS.
- `cargo fmt --all -- --check` — PASS.
- `git diff --check` — PASS.
- `cargo metadata --locked --no-deps --format-version 1` — PASS.

The C02 integration tests cover English, Mongolian, and mixed aliases; `if/else`; scalar equality; ordinary and nested `for`; empty loops; loop scope; `break`; `continue`; recursion; missing return paths; unreachable statements; and reference/MNVM/MNBC parity.

## 6. Security and resource gates

C02 must retain:

- Parser expression/nesting bounds.
- Runtime depth and work/fuel budgets.
- Checked allocation arithmetic.
- UTF-8-safe source spans.
- No panic-based user-input handling.
- Bytecode verification before execution.
- Explicit rejection of unsupported constructs.

Recursive calls and loops must not create an unbounded denial-of-service path inside the existing process-level limitations. Whole-process sandboxing remains outside the language implementation.

## 7. Completion decision

C02 can be accepted only when the approved subset is implemented in the source, tested in the reference path, differentially tested in MNVM where applicable, documented in canonical specs, and existing baseline tests still pass. If closure capture depends on an ownership model that is not ready, defer closure execution rather than introduce unsound semantics.

C02 is accepted for the bounded development subset. Reference runtime and MNVM/MNBC parity are verified by `crates/mn-core/tests/c02.rs`. Native/MLIR control-flow lowering, `while`, `loop`, assignment, closures, ownership, and broader control-flow AD remain deferred. Current external MLIR suites qualify only their existing bounded subset. See `C02_ACCEPTANCE_DECISION.md` for residual risks and release status.
