# Phase 21.1 CPU inference development checkpoint

Base e88d85d6ae07d67ee52f4330bd54b17d56431817. Optional mn-backend-openvino
uses a bounded C bridge against the OpenVINO 2025.4.0 Linux x86-64 C SDK.
The historical host checkpoint enumerated CPU only; the current local host enumerated CPU and GPU.
Single-input/single-output f32 tensors use copied buffers, bounded shape specialization,
one owned background request with start_async/wait, and upstream optional compilation caching.
Auto selection currently admits the measured CPU lane only. Never retry after submission.

With the pinned wheel extracted, set OPENVINO_ROOT to its openvino directory and
LD_LIBRARY_PATH to its libs subdirectory. Build with
`cargo build --release --locked -p mn-backend-openvino --features sdk`.
Run `target/release/mn-infer devices` or
`target/release/mn-infer model.onnx CPU 1,4 1,2,3,4`.
Set MN_OV_CACHE to a private cache directory to enable the upstream cache.
Run tools/openvino/conformance.py with the release binary as its argument and
onnx 1.19.1 plus OpenVINO 2025.4.0 on the Python path.

Current local conformance passed for static Add, two dynamic batch sizes and quantize/dequantize
in both ONNX and IR, compared with ONNX ReferenceEvaluator. Dtype at public ports
is f32; this Q/DQ test does not establish use of an integer hardware kernel.
Missing models, invalid extents, wrong shapes and unavailable NPU returned errors.
Local cached model compilation produced an artifact and consistent results. The run used
OpenVINO 2025.4.0, ONNX 1.19.1, and NumPy 2.2.6 on 2026-12-10.
Release-process timing in milliseconds, one cold and five subsequent runs:
cold process ms 51.396 warm process ms [48.887, 46.149, 45.299, 44.822, 46.942] median 46.149

SDK-free locked workspace debug and release builds, workspace tests, format and
Clippy passed. Feature-enabled release build and Clippy passed. The optional GenAI
sidecar uses local model directories; package import was verified, generation and
model licensing were not qualified. No upstream binaries, third-party models or
drivers are bundled. Keep pinned wheel LICENSE and licensing notices with any
future redistributions and audit all transitive components before release.

Historical remaining gates at checkpoint time included GPU/NPU hardware, calibrated multi-device MACE ranking, persistent sessions, cancellation, remote tensors, GenAI model validation, cache corruption/concurrency tests, and release SBOM. Current remediation has since added bounded same-process persistent sessions, cancellation, cache failure recovery, eight-caller CPU load, and request-limit cancellation coverage. Current residual gates are Intel GPU/NPU hardware, cross-process/production cache behavior, distributed service semantics, GenAI model validation, and signed release evidence. No distributed OpenVINO service exists in this repository.
