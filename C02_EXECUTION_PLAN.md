# C02 Execution Plan — Language Semantics

**Status:** PLAN ONLY — no C02 implementation performed
**Depends on:** C01 acceptance for baseline/planning
**Baseline:** `dbde0ae335b7dea6724a22741e12237bd3729767`

## 1. Objective

Extend the current bounded language semantics in a small, reviewable step. Preserve all existing v0.1-compatible behavior and bilingual alias equivalence. Start with control-flow and function-execution semantics instead of attempting the entire universal compiler roadmap.

C02 must not silently turn reserved syntax into partially defined behavior. Every accepted construct needs a normative rule, checker behavior, reference-runtime behavior, MNVM behavior where supported, diagnostics, and regression evidence.

## 2. Proposed scope

### In scope after explicit authorization

1. General block/control-flow representation needed for approved constructs.
2. A narrowly specified conditional expression/statement form.
3. A narrowly specified loop form with explicit bounds or termination rules.
4. `break`, `continue`, and `return` control-flow validation if the chosen syntax requires them.
5. Recursive direct function calls and complete return-path checking.
6. Function-value/closure design review. Implement only a bounded closure subset if capture semantics can be specified without pretending ownership/borrowing is implemented.
7. English/Mongolian aliases for every accepted keyword.
8. Reference-interpreter tests first, then MNVM/MNBC differential tests for the same subset.

### Out of scope

- Mutable bindings and assignment semantics.
- Ownership, borrowing, lifetimes, aliasing, or Rust-equivalent memory safety.
- Full arbitrary structs, enums, ADTs, pattern matching, and trait objects.
- Package resolver, registry, install scripts, and external dependencies.
- GPU execution, OpenVINO expansion, JIT, async, threads, and cross-platform native work.
- General N-dimensional tensors or higher-order AD.
- Unbounded parser recursion or removal of existing resource limits.

## 3. Specification gate

Before source edits, produce a short C02 semantic amendment referencing `SPEC.md` and `grammar.ebnf`. It must define:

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

No parser/checker/runtime implementation should begin until this semantic gate is approved.

## 4. Implementation sequence after approval

1. **AST/parser:** Add only approved nodes; keep parser nesting/entry budgets.
2. **Checker:** Validate condition types, branch result compatibility, loop control targets, return paths, recursion signatures, and resource accounting.
3. **Reference runtime:** Implement deterministic evaluation with fresh frames, existing limits, buffered output, and controlled diagnostics.
4. **MIR/MNVM:** Lower the same bounded constructs; verify branch targets, stack/register types, frames, fuel, and return behavior.
5. **CLI diagnostics:** Add English and Mongolian messages through the existing diagnostic path.
6. **Differential tests:** Compare reference runtime and MNVM on valid and invalid programs.
7. **Documentation:** Update only the canonical spec/grammar and current status evidence.

## 5. Acceptance tests

The following are proposed acceptance categories, not executed C02 results:

- Nested conditional execution with both language spellings.
- Bounded loop with zero, one, and multiple iterations.
- Nested loops with valid `break` and `continue` targets.
- Invalid `break`/`continue` outside loops.
- Recursive function with successful base case and bounded depth failure.
- Missing return path in non-unit function.
- Return type mismatch in reachable and unreachable functions.
- Deterministic left-to-right evaluation order.
- Fuel exhaustion and output buffering under control flow.
- Reference/MNVM output equivalence.
- Malformed syntax and type errors produce `Result` diagnostics, not panics.
- English, Mongolian, and mixed-keyword programs share semantic results.

Every test must record the actual command and result. No planned test may be reported as passed.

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

**Wait for explicit authorization before implementing C02.**
