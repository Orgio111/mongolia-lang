-- Neovim 0.10+; use the configured executable on PATH.
vim.lsp.start({ name = "mn-lsp", cmd = { "mn-lsp" }, root_dir = vim.fn.getcwd() })
