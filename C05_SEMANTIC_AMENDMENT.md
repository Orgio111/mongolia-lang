# C05 Semantic Amendment — Immutable Scope Lifetime Safety

## 1. Status

C05 accepts a bounded runtime hardening change called **C05-R1**. It changes implementation strategy, not source-language ownership semantics.

The supported source model remains:

- immutable `let` bindings;
- function-local frames;
- lexical branch and loop scopes;
- copied tensor and string values on variable reads;
- immutable collection derivation.

The following remain unsupported and reserved: `mut`, assignment, source-level ownership, moves, borrowing, lifetimes, references, views, and `unsafe` syntax.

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
