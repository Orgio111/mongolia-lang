# CPU targets and selection

| Path | Selection | Evidence and status |
| --- | --- | --- |
| x86-64 generic | Default ELF target. Scalar fallback for general shapes. Fixed four-column helper has no optional ISA requirements. | Forced baseline and normal dispatch both exercised at O0–O3. GCC vectorizer and disassembly evidence in verification/phase18. |
| x86-64 AVX2 | Inside the four-column shape guard, optimized builds query the compiler runtime's CPU capabilities before calling the target-qualified function. O0 uses the baseline helper. No FMA permission is inferred from AVX2. | Locally exercised on AMD EPYC 9V74. Input/output order is shared with the generic helper. |
| x86-64 AVX-512 | Optional benchmark translation unit built with -mavx512f only when the pinned Linux CPU advertises that flag. | Host experiment only. Output width is four f64 lanes. This option alone does not establish use of 512-bit vector instructions. |
| AArch64 NEON/SVE, other targets | Outside this native target's build matrix. | No hardware runs or distribution claim. |

The executable retains baseline startup instructions. Optional instructions are isolated in four_columns_avx2. GCC/Clang CPU builtins use runtime feature detection; a target-wide march=native would remove that fallback. The fixed 4×4 case admits no additional allocator, thread pool, public ABI symbol or external mathematical library beyond the platform libraries. Verify portability on a genuinely non-AVX2 host before distributing the candidate broadly. A forced fallback on the current host covers the algorithm only.
