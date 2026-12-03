# Proposed distributed boundary

Start with replicated inference workers and single-worker request affinity. Gate any implementation on a versioned authenticated transport (mutual TLS), bounded messages, model digest agreement, deadlines and cancellation propagation. Keep the cache local to its worker. On worker loss, discard partial cache; replay from the prompt only with client permission, unchanged weights and deterministic settings. A request ID and output index would allow clients to deduplicate replayed tokens.

Tensor sharding would additionally require a rank topology, collective ordering contract, compatible reduction precision and whole-group cancellation on rank loss. Training recovery needs synchronized model, optimizer and data cursor checkpoints. Test restart and rank failure before throughput or scaling measurements. This checkpoint implements only single-host inference.
