# Decoder conformance profile 1

Use tokens a–h mapped to 0–7, length 1–32, width 8, one causal head and a single residual block. Add learned absolute position and token embeddings. Project Q, K and V from that sum. Apply softmax to scaled prefix scores (divide by sqrt(8)), then multiply values, project and add the input residual. Apply RMS normalization with epsilon 1e-5. Apply two 8-by-8 matrices with intermediate ReLU, add the normalized residual, then multiply by the output head. All matrix products use row vectors and binary64 accumulation. Decode greedily with the lowest token ID winning ties.

Acceptance compares every output logit with an independent full-sequence masked reference, verifies generated tokens, detects corrupt input and exercises cancellation, timeouts and admission limits.
