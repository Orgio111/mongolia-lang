# C05 Semantic Amendment — Bounded Immutable Move and Scope Lifetime Safety

## 1. Status

C05 accepts two bounded changes: **C05-R1** runtime scope hardening and **C05-R2** explicit immutable move. C05-R1 changes implementation strategy. C05-R2 adds a deliberately narrow source transfer contract and does not claim general ownership safety.

The supported source model includes:

- immutable `let` bindings;
- function-local frames;
- lexical branch and loop scopes;
- copied tensor and string values on ordinary variable reads;
- explicit `move`/`шилжүүлэх` for local or parameter `string` and rank-2 tensor values;
- immutable collection derivation.

C05-R2 rules are: the operand is a variable; only `string` and rank-2 tensor values are accepted; the consumed binding cannot be read or moved again; shadowing creates a new binding; moves in branches and loops are rejected; function argument and return transfers are supported. Reference, MNVM, and MNBC round-trip parity is qualified, with MNBC v6 opcode 37 `Take`.

The following remain unsupported and reserved: `mut`, assignment, general ownership, borrowing, lifetimes, references, views, collection moves, implicit moves, and `unsafe` syntax. Move is rejected by current MLIR and AD lowering paths.

## 2. Scope representation

The reference runtime stores bindings in one stack per function invocation:

```text
bindings = [(name, value), ...]
```

A block records its current stack length. Bindings introduced in that block append to the stack. Leaving the block truncates the stack to its checkpoint. Lookup scans from the newest binding toward the oldest, preserving immutable shadowing semantics.

Loop iterations record and restore a separate checkpoint for each binder and body. This prevents an iteration binding or body-local value from leaking into the next iteration or enclosing scope.

## 3. Value boundaries

`values::read` remains the only reference-runtime environment-read boundary for values requiring independent storage:

- tensor payloads are copied with checked allocation and fuel charges;
- string bytes are copied with checked allocation and fuel charges;
- immutable scalar and collection values retain their existing value/structural-sharing behavior.

C05 does not claim that Rust allocator failures, process-wide memory, native resources, device buffers, or asynchronous tasks are globally bounded.

## 4. Control-flow cleanup

Checkpoint restoration occurs after every block result, including:

- normal fall-through;
- `return`;
- `break`;
- `continue`;
- evaluation and allocation errors.

This is an internal runtime invariant. It is not source-level lifetime analysis.

## 5. Backend contract

The reference interpreter, optimized MNVM, unoptimized MNVM, and MNBC round-trip retain equivalent observable behavior for the accepted C05 test subset. Unsupported ownership syntax continues to fail during frontend validation with a controlled diagnostic.
