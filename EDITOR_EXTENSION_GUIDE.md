Build with cargo build --release --locked -p mn-lsp. Put target/release/mn-lsp on
PATH and add editors/neovim to Neovim's runtimepath before filetype detection.
Open a .mn file, use gd via the client's definition binding and vim.lsp.buf.format().
Alternatively configure a stdio LSP client to launch mn-lsp for .mn files.
The server analyzes the open buffer in memory. Debug execution is an explicit
separate command. The Neovim adapter has not been exercised inside an editor here.
