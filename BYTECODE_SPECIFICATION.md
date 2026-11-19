# MNBC 1 wire format

The header is the four ASCII bytes MNBC followed by 01 00. All counts, dimensions, IDs, offsets and instruction operands are little-endian u32. Values and tables are packed without padding. The header precedes the entry function index, constant count and constants, then the function count and functions. Trailing bytes are rejected.

Constant tags are 1 (little-endian i64), 2 (little-endian binary64 bits), 3 (one Boolean byte 0 or 1), and 4 (byte count then valid UTF-8). Float literals must be finite. Runtime floats may include infinity or NaN. Each function stores parameter count, parameter types, result type, block count and blocks. Tags for unit, i64, f64, bool, string and rank-two f64 tensor are 0 through 5 respectively. Tensor carries rows then columns. Each block has an instruction count. Each instruction stores start and end source byte offsets, one opcode byte, and the immediate words in OPCODE_REFERENCE.md.

Loader limits are 16 MiB per file and 250,000 aggregate table items. Start and end must be ordered within the supported source size. Entry must take no parameters and return unit. Canonical encoding uses source-order functions, first-occurrence constants and exact floating-point bits. No source text is embedded. This is a development protocol.
