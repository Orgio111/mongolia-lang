# Tested capabilities

| Target | Tensor execution evidence | Scope |
|---|---|---|
| Native WebGPU on Mesa lavapipe | Executed WGSL through Vulkan | Bit-preserving rank-two f64 transpose |
| Native hardware Vulkan | Unverified | No physical adapter in this environment |
| Browser WebGPU | Unverified | Browser host pending |
| CUDA physical | PASS, bounded | NVIDIA GeForce RTX 4050 Laptop GPU, driver 620.85.02, CUDA 13.5.79, NVRTC 13, `compute_89`; f64 elementwise, sum, 2x2 and 2x3 matmul matched MNVM; `compute-sanitizer` reported 0 errors for matmul/sum |
| CUDA general backend | Partial / unqualified | No claim for f32, residency, stream overlap, context reuse, device loss, aggregate quotas, or performance |
| OpenVINO CPU live | PASS, bounded | OpenVINO 2025.4.0 CPU Add model; persistent cache/session reuse, 8 concurrent requests, cache failure recovery, and cooperative cancellation live test passed |
| OpenVINO physical GPU/NPU | NOT QUALIFIED | Device enumeration is not physical inference evidence; Intel hardware was not available |
| MNVM | CPU reference | Existing language semantics |

No f32 substitution is permitted. Physical CUDA evidence is limited to the exact
workloads above. OpenVINO GPU/NPU and broader device semantics require separate
hardware qualification.
