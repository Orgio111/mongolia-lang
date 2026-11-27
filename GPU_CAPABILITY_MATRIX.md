# Tested capabilities

| Target | Tensor execution evidence | Scope |
|---|---|---|
| Native WebGPU on Mesa lavapipe | Executed WGSL through Vulkan | Bit-preserving rank-two f64 transpose |
| Native hardware Vulkan | Unverified | No physical adapter in this environment |
| Browser WebGPU | Unverified | Browser host pending |
| CUDA | CPU driver test double | Physical verification open in Phases 19–20 |
| MNVM | CPU reference | Existing language semantics |

No f32 substitution is permitted. Arithmetic, reduction and matmul require a
separate strict numerical capability before portable device dispatch.
