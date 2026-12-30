# MNBC 1 wire format

The header is the four ASCII bytes MNBC followed by 01 00. All counts, dimensions, IDs, offsets and instruction operands are little-endian u32. Values and tables are packed without padding. The header precedes the entry function index, constant count and constants, then the function count and functions. Trailing bytes are rejected.

Constant tags are 1 (little-endian i64), 2 (little-endian binary64 bits), 3 (one Boolean byte 0 or 1), and 4 (byte count then valid UTF-8). Float literals must be finite. Runtime floats may include infinity or NaN. Each function stores parameter count, parameter types, result type, block count and blocks. Tags for unit, i64, f64, bool, string and rank-two f64 tensor are 0 through 5 respectively. Tensor carries rows then columns. Each block has an instruction count. Each instruction stores start and end source byte offsets, one opcode byte, and the immediate words in OPCODE_REFERENCE.md.

Loader limits are 16 MiB per file and 250,000 aggregate table items. Start and end must be ordered within the supported source size. Entry must take no parameters and return unit. Canonical encoding uses source-order functions, first-occurrence constants and exact floating-point bits. No source text is embedded. This is a development protocol.

## MNBC 2 extension
The Phase 13 header uses 02 00 for extension images. COMPILER_ARCHITECTURE.md describes new type and instruction tags. Array type tag 6 carries one u32 length. Nominal type tag 12 carries a u32 encoding 8 × declaration ID + 2 × scalar ID + layout bit. Scalar IDs 0–3 mean i64, f64, bool and string. Layout bit 1 denotes a binary sum. The declaration index fits u16. Exact standard operation IDs live in crates/mn-core/src/frontend/builtin.rs. All opcode immediates are little-endian u32. A legacy-only image still uses the smaller version number.

## MNBC 3

Header bytes 03 00 select the Phase 14 table. Opcode 26 also accepts internal operation IDs 30 and 31. Encoding chooses the lowest version supporting all instructions and types in the image. A scalar derivative using only MNBC 1 instructions still emits MNBC 1. The decoder accepts versions 1 through 3, checks every instruction against its header, then verifies stack operand types, arity and result types. Version 3 requires at least one derivative primitive. The previous reader policy for version 2 images containing only legacy instructions is preserved. Earlier readers reject the version 3 header.

## MNBC 4 bounded C02 control flow

Header bytes 04 00 select the C02 scoped-control table. Version 4 is required for `ForEnter`, `ForNext`, `ClearIter`, absolute local binding (`BindAt`/`TryBindAt`), and `Unreachable`. `ForEnter` consumes an `Array<i64>` or integer sequence, records the loop iteration state, binds the first item, and branches to the body or exit block. `ForNext` advances the active nearest iteration and branches to the body or exit block. `ClearIter` removes the nearest active iteration for `break`; `continue` branches to the loop transition block without clearing it. Absolute local slots preserve lexical locals across CFG edges. `Unreachable` is a terminal verifier-sealed instruction and traps if reached.

The decoder accepts versions 1 through 4, rejects version 4 unless the image contains a v4-required primitive, checks all branch and local operands, and rejects an image whose required version is newer than its header. MNBC 1–3 remain decodable. C02 v4 does not qualify native/MLIR lowering or process-level sandbox isolation.

## MNBC 5 bounded C03 nominal records

Header bytes `05 00` select the C03 multi-field nominal table. Opcode 27 is encoded as `Data(operation, layout, arity)`, with all three operands stored as little-endian u32 words. `Record` consumes one scalar per declared field; named `Field(index)` access consumes one nominal value and returns the selected scalar. Legacy `First`, `Second`, `Payload`, and `Tag` operations retain their existing meanings.

A multi-field nominal layout, a named `Field(index)` operation, or any data operation whose arity is not one requires version 5. Function parameter/result types containing a multi-field nominal layout also require version 5, even when the function body has no data opcode. MNBC 1–4 remain decodable for legacy single-field records and binary enums; a lower-version header carrying a v5-required type or operation is rejected. A version-5 header without a v5-required primitive is rejected as non-canonical. C03 v5 does not qualify native/MLIR multi-field lowering or process-level isolation.

## MNBC 6 bounded immutable move

Header bytes `06 00` select the C05 explicit move table. Opcode 37 is `Take(slot)`: it consumes the value in a checked local or parameter slot and places that value on the operand stack without a read-copy. The slot is marked moved and cannot be read or taken again. The verifier permits `Take` only for `string` and rank-2 tensor types and rejects use-after-move on every checked path. A version-6 image must contain a move operation; versions 1–5 reject opcode 37 or any image whose required format is 6. This is a bounded source transfer, not a general ownership, borrowing, lifetime, mutation, or sandbox contract.

## MNBC 12 string byte access

Header bytes `0C 00` select MNBC 12. Builtin operation ID 49 is `std::string::byte_at(string, i64) -> Option<i64>`; it requires version 12, and earlier versions reject an image containing it. Bytecode IDs 0-48 are unchanged. Out-of-range or negative indexes produce `None` at runtime. The decoder accepts versions 1 through 12 and rejects a version-12 header without this primitive as non-canonical.
