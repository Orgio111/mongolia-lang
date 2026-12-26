# Phase 21.1 — optional OpenVINO model inference

**Decision:** registered in Unified Master Architecture v3.0. **Maturity:** planned external integration. **Schedule:** Phase 21.1, dependency-gated; no release date. Parent checkpoint 83b14c751987a2f547819fd844310f01d9d4729a. Registration does not close the Phase 19–21 device gates.

## Boundary and selection

MACE (Mongolia Adaptive Compute Engine) may delegate an explicit imported-model inference request to the future optional Rust crate `mn-backend-openvino`. General Mongolia execution continues through its existing compiler, native autodiff, MNVM, LLVM/MLIR and CUDA paths. Imported models are opaque to AD unless a separately verified derivative contract is supplied. Neither source grammar nor bytecode changes for registration.

Keep the crate outside default build/link paths. Adding it as a functional workspace member requires an SDK-absent CI lane, including workspace-wide Cargo checks. Use a feature-gated runtime loader or equivalent design that passes that lane. Prefer upstream release artifacts with pinned checksums. Do not vendor the upstream tree. No new CLI flags are registered at this stage.

MACE must discover actual plugin device IDs, including CPU, Intel GPU and Intel NPU candidates. Filter by format, operators, dtype/precision, bounded shape profile, device memory and availability; validate eligibility by compiling the model. Rank eligible candidates using reproducible measurements keyed to the model, runtime and device; use a documented deterministic tie-break. Report selected device and fallback reason. An explicit device request fails if unavailable. Automatic fallback is allowed before submission only and only within the caller's precision and placement policy. Do not replay a submitted request implicitly.

## Implementation sequence and exit evidence

| Step | Deliverable | Acceptance evidence |
|---|---|---|
| A. Dependency readiness | Select and pin a mutually compatible runtime, headers, model frontends, plugins, platform and Rust toolchain. Inventory GenAI independently. | SDK-free default build, C ABI link/load probe, runtime version and device inventory, redistributable fixture and license manifest. Hardware availability qualifies each lane independently. |
| B. Safe model session | Private audited unsafe C bindings; safe owners for core, model, compiled model, request and tensor. Load local ONNX or IR XML with its BIN weights. | Run equivalent ONNX and IR fixtures on a named CPU. Reject missing weights, unknown formats/operators and incompatible ABI. Verify every status, null result, string ownership and destructor. No unwinding across callbacks. |
| C. Tensor contract | Check port count/name, dtype, rank, fixed extents, interval bounds and actual dynamic output shape. Check element/byte products before allocation. Use explicitly bounded concrete shapes. | Static/dynamic inputs, rejected bounds, integer overflow, empty tensors and mixed dtypes. Recheck dynamic output size against admission limits before exposing it. |
| D. Async and interchange | Requests own or retain compiled models and all buffers until completion. Model states: idle, submitted, terminal. Copy by default. Borrow contiguous aligned host buffers only when exclusive-write/shared-read lifetimes survive callbacks. Remote tensors require proven context/device/layout compatibility. | Test cancel-versus-complete, timeout, drop in flight, failed submission, callback races, teardown and per-request limits. Timeout alone never authorizes memory reuse. Translate errors into bounded bilingual diagnostics at the call site. |
| E. Compilation/cache and dispatch | Isolate writable cache. Key on complete model and weights, runtime/plugin/driver/device, shapes, compile properties and precision. Use supported upstream caching per device. | Cold compile, warm hit, changed weights, corrupted entry, concurrent writers and cache-disabled equivalence. Explicitly record actual execution devices. |
| F. Quantization and GenAI | Execute already-quantized models with declared input/output scales and precision policy. Add GenAI behind a second optional dependency with separately pinned runtime, tokenizer and model artifacts. Use its supported ABI; if necessary, review a narrow C shim around C++ with exception translation. | Compare quantized outputs with an independent reference using prespecified per-output error/accuracy bounds. For GenAI verify fixed prompts, tokenizer identity, greedy output, stop conditions, cancellation and KV-cache limits. Qualify GPU/NPU on named devices with actual model runs. |

## Correctness, measurement and distribution

Record fixture hashes, reference runtime, seeds, preprocessing, shape profiles, absolute/relative tolerances and NaN policy before running comparisons. Use hand-computed small tensors and an independent ONNX runtime reference. Include unsupported models and unavailable-device tests. A successful device enumeration is insufficient evidence for an inference claim.

Benchmark a fixed input corpus and concurrency level; record hardware, OS, driver, runtime/plugins, model hash, precision and power settings. Separate model load, cold/warm compile, transfers, first inference, completed-request p50/p95 latency, throughput and peak memory. Record warmups, repetitions, raw samples and dispersion. Compare identical models and outputs under the same policy. No performance figures are available for this registration.

Before redistribution inventory each shipped binary, plugin, frontend, tokenizer, model and driver. Review the pinned release's Apache-2.0 terms, NOTICE where supplied, third-party notices and model-specific licenses. Generate a component-level SBOM with versions, source, license and checksum; retain required notices and modification attribution. Exclude components without verified redistribution rights. Mongolia's existing license choice remains applicable to Mongolia code.

## Readiness at registration

The local pkg-config probe for openvino failed. That probe alone does not establish SDK absence or readiness via another installation method. No OpenVINO ABI, inference, numerical, performance, redistribution or physical-device lane has been qualified. Start A before implementing B. GenAI and hardware-specific acceptance may progress on their own dependency schedules.

Upstream references: [OpenVINO](https://github.com/openvinotoolkit/openvino), [GenAI](https://github.com/openvinotoolkit/openvino.genai), [model caching](https://docs.openvino.ai/2025/openvino-workflow/running-inference/optimize-inference/optimizing-latency/model-caching-overview.html).
