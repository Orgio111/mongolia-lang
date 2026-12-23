# AUTONOMOUS NEXT ACTIONS

1. Confirm baseline `cargo test --workspace --locked` (`task-89`) passes and record exact counts in `AUTONOMOUS_TEST_RESULTS.md`.
2. Commit U00 audit checkpoint files locally.
3. Implement Step 2: MNBC 18 primitives (`SetAt`, `Append`, `Slice`, `FileExists`, `RemoveFile`, `MakeDir`, `MonotonicNs`, `UnixMs`, `OsRandom`), VM O(1) COW optimization, `BootstrapBudget` + `mn bootstrap`, and U14 `std/*.mn` modules.
4. Implement Step 3: `SELFHOST_LANGUAGE_PROFILE.md` and `selfhost/src/{arena,unicode,lexer,parser,sema}.mn`.
5. Implement Step 4: `selfhost/src/{mir_ssa,opt,bytecode,mnvm}.mn`.
6. Implement Step 5: `selfhost/src/{runtime_native,codegen_x86_64,codegen_aarch64,codegen_wasm,elf_linker}.mn`.
7. Implement Step 6: `selfhost/src/{tools,main}.mn`.
8. Implement Step 7: 4-stage bootstrap fixed-point verification + `selfhost/verify_independence.sh`.
9. Implement Step 8: Full regression sweep, security scan, final documentation, and clean commit.
