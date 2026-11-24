# MNTR 1 · CPU training checkpoints

The trainer saves a complete state immediately after the recorded number of successful parameter updates. Loading it restores model weights, optimizer state, learning rate, initialization seed, batch size, training rows and the position of the next batch. Execution backend is a caller choice. The optimizer constants, seven parameter positions and model semantics are frozen by this format version. See OPTIMIZER_SPECIFICATION.md and NEURAL_NETWORK_API.md.

## Wire layout

Integer and binary64 fields use little-endian byte order. Parameter ordering is w0,b0,w1,b1,v0,v1,c. Each pair of input and target is one scalar regression example.

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 4 | ASCII MNTR |
| 4 | 2 | Version 1, unsigned |
| 6 | 8 | Eight single-byte fields: model ID 1, binary64 dtype ID 1, input width 1, hidden width 2, output width 1, parameter rank 2, parameter shape 7 × 1 |
| 14 | 1 | Optimizer ID (1 SGD, 2 Adam, 3 AdamW) |
| 15 | 1 | Batch size 1–8 |
| 16 | 2 | Training row count N, 1–1024 |
| 18 | 8 | Completed steps, unsigned |
| 26 | 8 | Initialization seed, unsigned |
| 34 | 8 | Learning rate, binary64 |
| 42 | 168 | Weights, first moments and second moments, seven binary64 elements each |
| 210 | 16N | Input and target binary64 pairs in training order |
| 210 + 16N | 4 | CRC-32/ISO-HDLC of all preceding bytes, unsigned |

The exact length is 214 + 16N bytes. A decoder checks the size and checksum, model descriptor, recognized version, optimizer state invariants and finite data. Float bits, including signed zero, survive a round trip. CRC detects accidental corruption. Authenticating a checkpoint from an external publisher requires a separate signature scheme. An incompatible model, optimizer update formula or layout requires a new version.

The trainer creates and synchronizes a temporary regular file in the destination directory. It publishes the complete bytes with an exclusive hard link, then removes its temporary link. Existing destination files are preserved, including on concurrent saves; use a fresh output name per checkpoint. The directory and filesystem must allow hard links. A process killed before cleanup may leave a temporary file. The directory entry has no power-loss durability guarantee. Use ordinary files and trusted filesystem paths for both input and output.

## Training data

The loader accepts a UTF-8 file up to 131072 bytes with 1–1024 rows. Each line contains exactly two finite decimal binary64 values separated by an ASCII comma. Decimal fractions, signs and decimal exponents are accepted. Surrounding field whitespace and a final newline are allowed. LF and CRLF line endings work. A header or empty record is invalid.

Batch position uses the completed step counter. For N rows and batch size B, split the input into consecutive chunks of B in file order, including the shorter final chunk. Step s uses chunk s mod ceil(N/B). B may exceed N. The training loss averages over the actual chunk length. Embedded checkpoint rows are authoritative on resume. The file layout bounds deserialization and stores data directly; it contains no paths, code or executable hooks.
