The release server passed scripts/phase22_protocol.py over real stdio, separately
negotiating UTF-8 and UTF-16. Both sessions opened the Mongolian matmul example,
applied full and ranged edits, resolved a function, formatted a bilingual source,
published a semantic error and shut down. Rust tests cover surrogate and UTF-8
boundaries, CRLF, comment/string preservation and formatter idempotence.
mn-debug stepped through matmul_mn.mn and produced [[19,22],[43,50]].
