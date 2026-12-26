# Distributed OpenVINO (bounded, implemented)

`tools/openvino/distributed_worker.py` is an optional host-side inference
service. It is not part of the Mongolia language or `mn` compiler contract.

Scope of protocol v1:

- One worker process loads one operator-configured model (ONNX, or OpenVINO IR
  `.xml` with its `.bin`). Clients never supply a model path, device, or URL.
- Mutual TLS 1.2+ with certificate verification on both sides. The server
  requires a client certificate chained to the configured CA; the client
  verifies the server hostname.
- Length-prefixed JSON, 1 MiB maximum frame, strict field set, versions must
  match, `model_sha256` must equal the digest of the loaded model bytes
  (`.xml` and `.bin` together for IR), shape rank <= 8, element count
  <= 1,000,000, all values finite numbers (bools rejected).
- One input / one output float32 model. Fixed worker pool (1-8). A request
  carries a deadline (1-120 s); inference runs asynchronously and is cancelled
  on deadline expiry or client disconnect. No automatic replay on worker
  loss: the client sees an error and may retry explicitly.
- Each connection carries exactly one request.

Verified by `tools/openvino/distributed_conformance.py` on this host: two
separate worker processes on 127.0.0.1 returned exact output `[12.5, 4.0]`
for the shared fixture; wrong model digest, unknown fields, bool values,
oversized declared frames, and a rogue-CA client certificate were rejected;
a 1 ms deadline produced an error and the worker stayed healthy; disconnect
cancellation was followed by a correct fresh request; 16 concurrent requests
across both workers returned exact results.

Not implemented or not verified: tensor sharding, distributed caching,
training recovery, multi-host deployment, persistent sessions across worker
restart, and any throughput claim. Worker loss mid-request is surfaced as a
transport error, never as a fabricated result.
