# Vulkan route

WGSL → wgpu-native → Vulkan compute pipeline. The worker selects the first
enumerated adapter reporting Vulkan, checks storage and dispatch limits and
rejects unavailable adapters. Software ICDs are supported for conformance.
The worker exposes no separate raw Vulkan CLI backend or user-supplied SPIR-V.
Only the native Mesa software route has local execution evidence.
