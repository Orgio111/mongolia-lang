# MNLM version 1

The eight-byte header contains ASCII MNLM followed by bytes 1, 8, 32, 8 (version, width, context, vocabulary). Store row-major little-endian binary32 matrices in token-embedding, position-embedding, query, key, value, attention-output, up, down and head order. Only the position matrix has 32 rows; the others each have eight. All have eight columns. Append a 32-byte SHA-256 digest of header and payload. The decoder enforces exact length, header, digest, finiteness and absolute weight limit 16 before constructing the model. There are no serialized functions or paths.

Canonical fixture SHA-256 including the embedded digest is a5ddf6be8bea4ad1c04ccb0a91896743ea444f69f7f6dd295904a9bb9444285a. A checksum detects corruption; deployments must obtain the expected digest from a trusted channel. Load from a trusted filesystem path to a regular file in a directory under application control. Untrusted model bytes cannot choose the file path.
