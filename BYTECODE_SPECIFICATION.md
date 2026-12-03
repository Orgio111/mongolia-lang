# MNBC 1 wire format

The header is the four ASCII bytes MNBC followed by 01 00. All counts, dimensions, IDs, offsets and instruction operands are little-endian u32. Values and tables are packed without padding. The header precedes the entry function index, constant count and constants, then the function count and functions. Trailing bytes are rejected.

Constant tags are 1 (little-endian i64), 2 (little-endian binary64 bits), 3 (one Boolean byte 0 or 1), and 4 (byte count then valid UTF-8). Float literals must be finite. Runtime floats may include infinity or NaN. Each function stores parameter count, parameter types, result type, block count and blocks. Tags for unit, i64, f64, bool, string and rank-two f64 tensor are 0 through 5 respectively. Tensor carries rows then columns. Each block has an instruction count. Each instruction stores start and end source byte offsets, one opcode byte, and the immediate words in OPCODE_REFERENCE.md.

Loader limits are 16 MiB per file and 250,000 aggregate table items. Start and end must be ordered within the supported source size. Entry must take no parameters and return unit. Canonical encoding uses source-order functions, first-occurrence constants and exact floating-point bits. No source text is embedded. This is a development protocol.

## MNBC 2 extension
The Phase 13 header uses 02 00 for extension images. COMPILER_ARCHITECTURE.md describes new type and instruction tags. Array type tag 6 carries one u32 length. Nominal type tag 12 carries a u32 encoding 8 × declaration ID + 2 × scalar ID + layout bit. Scalar IDs 0–3 mean i64, f64, bool and string. Layout bit 1 denotes a binary sum. The declaration index fits u16. Exact standard operation IDs live in crates/mn-core/src/frontend/builtin.rs. All opcode immediates are little-endian u32. A legacy-only image still uses the smaller version number.

## MNBC 3

Header bytes 03 00 select the Phase 14 table. Opcode 26 also accepts internal operation IDs 30 and 31. Encoding chooses the lowest version supporting all instructions and types in the image. A scalar derivative using only MNBC 1 instructions still emits MNBC 1. The decoder accepts all three versions, checks every instruction against its header, then verifies stack operand types, arity and result types. Version 3 requires at least one derivative primitive. The previous reader policy for version 2 images containing only legacy instructions is preserved. Earlier readers reject the version 3 header.
