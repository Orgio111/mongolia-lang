# Verified target

Native Linux x86-64, wgpu-py 0.31.1, Mesa lavapipe 25.0.7, LLVM 19.1.7.
tools/webgpu/conformance.py compared four seeded shapes byte-for-byte with
row-major transposition, including exceptional bit patterns and partial workgroups.
English and Mongolian source programs matched MNVM stdout. Four malformed worker
requests failed; unsupported source matmul produced E_WEBGPU. The inherited CUDA
host-driver suite passed. No browser or physical GPU comparisons were executed.
