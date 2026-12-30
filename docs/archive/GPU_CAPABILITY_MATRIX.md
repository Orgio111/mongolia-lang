# Tested capabilities

| Target | Tensor execution evidence | Scope |
|---|---|---|
| Native WebGPU on Mesa lavapipe | Historical bounded evidence only; current C13 rerun blocked because Python `wgpu` is unavailable | Bit-preserving rank-two f64 transpose |
| Native hardware Vulkan | Unverified | No physical adapter in this environment |
| Browser WebGPU | Unverified | Browser host pending |
| CUDA physical | PASS, bounded, re-executed C13 | NVIDIA GeForce RTX 4050 Laptop GPU, driver 620.85.02, CUDA 13.5.79, NVRTC 13, `compute_89`; f64 elementwise, sum, 2x3 matmul, English/Mongolian parity, malformed protocol, budget/device failures, and `compute-sanitizer` workloads passed; see `C13_BUILD_VERIFICATION.md` |
| CUDA general backend | Partial / unqualified | No claim for f32, residency, stream overlap, context reuse, device loss, aggregate quotas, or performance |
| OpenVINO CPU/conformance | PASS, bounded | OpenVINO 2025.4.0 SDK tests passed; Python static/dynamic/INT8 synthetic conformance matched ONNX references; external-fixture live CPU/cache/cancellation stress also passed. Fixtures are not committed. |
| OpenVINO physical GPU | PASS, bounded | Add inference passed on `GPU.0` Intel UHD iGPU and `GPU.1` NVIDIA RTX 4050 dGPU; generic `GPU` alias resolved to `GPU.0`. This does not qualify all models, device loss, or production load. |
| OpenVINO physical NPU | NOT QUALIFIED | No Intel NPU hardware/plugin execution evidence |
| MNVM | CPU reference | Existing language semantics |

No f32 substitution is permitted. Physical CUDA evidence is limited to the exact
workloads above. OpenVINO GPU evidence is limited to the exact Add inference above;
NPU, WebGPU current execution, broader device semantics, cancellation load, and
production service behavior require separate qualification. C13 machine-readable
evidence is in `verification/c13/C13_GPU_CONFORMANCE.json`.
