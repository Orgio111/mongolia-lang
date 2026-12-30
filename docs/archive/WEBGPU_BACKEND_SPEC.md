# Native WebGPU interop

Install wgpu==0.31.1 into the Python 3 environment of the worker and copy
tools/webgpu/mn-webgpu-worker beside the release mn executable with its executable
bit set. A native Vulkan ICD must be installed and discoverable. Use the worker's
--probe to print the selected adapter identity. Run mn run FILE --backend webgpu.
Native wgpu validates the WGSL shader and storage bindings before submission.
One workgroup has 64 invocations; partial groups guard the final elements.
Output is published only after synchronous readback and device teardown. The
current worker creates a new device and pipeline per operation. A browser port
requires asynchronous JS bindings, browser permissions and a separate test runner.
