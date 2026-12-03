# Device state transitions

Current worker: request admitted → context created → buffers allocated → inputs copied
→ kernel queued → context synchronized → result copied → context retired → output published.
On failure, discard results. A worker process owns its context until teardown.
Future asynchronous retirement requires one event per dependency chain; dropping
a host handle only removes its host reference. Reuse requires all dependent events
to have succeeded. Failed contexts must never return storage to a shared pool.
