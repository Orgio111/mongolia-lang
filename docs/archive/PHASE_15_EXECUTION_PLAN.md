# Phase 15 · Deterministic CPU training

Start from the verified Phase 14 branch and repeat its scalar, tensor and wire conformance tests. Pin a CPU reference dataset, a small two-layer model, parameter shapes, reduction order and initial weights. Define the library API and training/evaluation modes before modifying the compiler.

1. Provide a dense layer and one documented activation with an analytic derivative and numerical checks around its domain boundaries. Define parameter grouping for multiple trainable tensors. Phase 14 exposes one differentiated parameter per call.
2. Implement a scalar loss and immutable parameter updates. Compare one SGD step, including its sign and learning rate, against an independent reference. Specify Adam state, epsilon placement, bias correction and step-counter overflow before admitting Adam.
3. Run a seeded training/evaluation fixture. Record the initial and final loss, every optimizer update on a small reference batch, and interpreter versus MNVM agreement. Test deterministic batching and invalid dtype/shape errors.
4. Specify versioned model and optimizer checkpoints with bounded sizes, shape/dtype validation and safe rejection of truncated data. Compare resumed training with uninterrupted training on identical inputs.
5. Measure steps per second, peak memory, training loss and derivative error on the same host. Review the v0.3 release gates, native CI and outstanding allocator limits before proposing a release.

Deliver NEURAL_NETWORK_API.md, OPTIMIZER_SPECIFICATION.md, TRAINING_RUNTIME.md, MODEL_SERIALIZATION.md, REPRODUCIBLE_TRAINING_EXAMPLE.md and V0.3_RELEASE_READINESS.md. Phase 15 passes when a model trains, evaluates, saves, reloads and resumes under both backends with documented accuracy and resource limits.
