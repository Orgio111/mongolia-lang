mn-debug FILE explicitly compiles a standalone source to unoptimized verified MNVM
instructions. s steps one instruction, b LINE resumes to a source line, c continues.
The prompt shows function, block, PC, one-based line and half-open UTF-8 byte range.
VM traps include the available frame coordinates. Native debug information,
live variable inspection, multi-file mapping and DAP integration are pending.
