# Portable execution contract

Use the verified MNVM program and existing work accounting. The initial portable
kernel transposes a nonempty contiguous rank-two f64 tensor. Move each element as
two u32 words to preserve every bit, including signed zeros and NaN payloads.
Keep scalar execution and non-offloaded builtins in the VM. Reject requests to
offload tensor arithmetic or reduction without strict f64 semantics. The initial
native WebGPU implementation selects a Vulkan adapter explicitly. Source syntax
and MNBC encoding are unchanged. Browser execution requires a separate host.
