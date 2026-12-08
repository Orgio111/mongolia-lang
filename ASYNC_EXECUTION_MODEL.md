# Proposed async contract

Submission acquires strong references to allocations and pinned staging buffers.
A write waits for preceding readers and the preceding writer. A read waits for
the preceding writer. Publication and host reuse require successful completion.
On failed event query, quarantine the entire context until teardown. Device IDs
are part of every handle. Peer copies require explicit peer capability; otherwise
a future implementation must stage through bounded host memory. Current workers
synchronize one launch before copying to the host. Streams and peer copies are pending.

Implemented on the worker path: explicit nonblocking stream, event recorded after launch,
and host event synchronization before download. A context barrier orders pageable uploads
before the nonblocking stream. Explicit MN_CUDA_DEVICE selects an ordinal per transaction.
Concurrent host-visible futures, pinned async copies, peer access and stream overlap are pending.
