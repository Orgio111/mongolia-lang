mn-debug FILE explicitly compiles a standalone source to unoptimized verified MNVM
instructions. s steps one instruction, b LINE resumes to a source line, c continues,
v lists current frame locals (formatted values, top frame only). The prompt shows
function, block, PC, one-based line and half-open UTF-8 byte range.
VM traps include the available frame coordinates. Native debug information,
multi-file mapping and DAP integration are pending.
Verified by `scripts/c17_toolchain.py`.
