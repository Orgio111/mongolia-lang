# Phase 24 CPU inference experiment

The package under experimental/inference contains a dependency-free Python reference runtime. Model weights are immutable and shared. Each request owns a separate sequence, attends to its own prefix, and releases its KV state on return or exception. The service is a local application interface. Deployment requires Python 3.11+ and a trusted application selecting the model path. NumPy is only used to test the implementation.

## Model card

MNLM profile 1 is an original, untrained decoder fixture distributed under the repository's MIT OR Apache-2.0 terms. Its deterministic generator uses seed 24 and no training corpus. Its intended use is operator conformance. It understands eight ASCII characters; a generated sequence carries no natural-language meaning. Quality is evaluated by logit and greedy-token agreement. The model has 768 weights (96 rows of width eight). See TRANSFORMER_OPERATOR_SPEC.md for evaluation order. Stored fixture digest is in MODEL_FORMAT_AND_SECURITY.md.

An existing Mongolia interpreter and MNVM execute the query projection in differential tests. The full decoding loop runs in the host runtime. Native integration will need a tensor softmax, a bounded state representation, and a tested graph lowering.
