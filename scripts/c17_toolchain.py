#!/usr/bin/env python3
"""C17 developer toolchain verification: LSP + fmt + repl + debugger smoke."""
import json, subprocess, sys, tempfile, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)

def lsp_probe(binary):
    results = {}
    for enc in ("utf-16", "utf-8"):
        p = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        def send(method, params, id=None):
            obj = dict(jsonrpc="2.0", method=method, params=params)
            if id is not None: obj["id"] = id
            data = json.dumps(obj).encode()
            p.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data); p.stdin.flush()
        def read():
            headers = {}
            while True:
                line = p.stdout.readline()
                if not line or line == b"\r\n": break
                k, v = line.split(b":", 1); headers[k.lower()] = v
            return json.loads(p.stdout.read(int(headers[b"content-length"])))
        send("initialize", {"capabilities": {"general": {"positionEncodings": [enc]}}}, 1)
        init = read()
        caps = init["result"]["capabilities"]
        assert caps["positionEncoding"] == enc, caps
        for k in ("hoverProvider", "referencesProvider", "renameProvider", "signatureHelpProvider", "semanticTokensProvider"):
            assert k in caps, f"missing {k}"
        send("initialized", {})
        src = "fn add(a: i64, b: i64) -> i64 { return a + b; }\nfn main() { print(add(1, 2)); }\n"
        uri = "file:///c17.mn"
        send("textDocument/didOpen", {"textDocument": {"uri": uri, "version": 1, "text": src, "languageId": "mongolia"}})
        d = read(); assert d["params"]["diagnostics"] == [], d
        # hover on add call (line 1, char 20 approx -> inside 'add')
        send("textDocument/hover", {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 19}}, 2)
        h = read(); assert h["result"] is not None and "add" in h["result"]["contents"]["value"], h
        results[f"hover_{enc}"] = h["result"]["contents"]["value"]
        # references of add
        send("textDocument/references", {"textDocument": {"uri": uri}, "position": {"line": 0, "character": 4}, "context": {"includeDeclaration": True}}, 3)
        r = read(); assert r["result"] and len(r["result"]) >= 2, r
        results[f"refs_{enc}"] = len(r["result"])
        # signatureHelp inside add(
        send("textDocument/signatureHelp", {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 23}}, 4)
        sh = read(); assert sh["result"] is not None and sh["result"]["signatures"][0]["parameters"], sh
        results[f"sighelp_{enc}"] = sh["result"]["signatures"][0]["label"]
        # semantic tokens
        send("textDocument/semanticTokens/full", {"textDocument": {"uri": uri}}, 5)
        st = read(); assert st["result"] is not None and len(st["result"]["data"]) >= 20, st
        results[f"semtok_{enc}"] = len(st["result"]["data"])
        # rename add -> sum
        send("textDocument/rename", {"textDocument": {"uri": uri}, "position": {"line": 0, "character": 4}, "newName": "sum"}, 6)
        rn = read(); assert rn["result"] is not None and "sum" in json.dumps(rn["result"]), rn
        results[f"rename_{enc}"] = "ok"
        # multi-doc: open second doc, diagnostics independent
        send("textDocument/didOpen", {"textDocument": {"uri": "file:///other.mn", "version": 1, "text": "fn main() { print(1); }", "languageId": "mongolia"}})
        d2 = read(); assert d2["params"]["diagnostics"] == [], d2
        results[f"multidoc_{enc}"] = "ok"
        send("shutdown", {}, 7); assert read()["result"] is None
        send("exit", {}); p.stdin.close(); assert p.wait(timeout=5) == 0
    return results

def main():
    mn = ROOT / "target/debug/mn"
    lsp = ROOT / "target/debug/mn-lsp"
    dbg = ROOT / "target/debug/mn-debug"
    for b in (mn, lsp, dbg):
        assert b.exists(), f"build first: {b} missing (cargo build --workspace --locked)"
    out = {}
    out["lsp"] = lsp_probe(lsp)
    # fmt
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "t.mn"
        f.write_text("fn   main()   { print(1); }")
        r = run([str(mn), "fmt", str(f)])
        assert r.returncode == 0, r.stderr
        assert f.read_text() == "fn main() { print(1); }", repr(f.read_text())
        out["fmt"] = "ok"
        r2 = run([str(mn), "fmt", str(f), "--check"])
        assert r2.returncode == 0, r2.stderr
        out["fmt_check_idempotent"] = "ok"
    # repl
    r = run([str(mn), "repl"], input="1 + 2\n.quit\n")
    assert r.returncode == 0 and "3" in r.stdout, (r.returncode, r.stdout, r.stderr)
    out["repl"] = "ok"
    # debugger: v then c
    r = run([str(dbg), str(ROOT / "examples/functions.mn")], input="v\nc\n")
    assert r.returncode == 0 and "42" in r.stdout, (r.returncode, r.stdout, r.stderr)
    out["debugger"] = "ok"
    vdir = ROOT / "verification/c17"; vdir.mkdir(parents=True, exist_ok=True)
    rec = {"phase": "C17", "status": "PASS", "lsp": out["lsp"], "fmt": out["fmt"], "repl": out["repl"], "debugger": out["debugger"]}
    (vdir / "C17_TOOLCHAIN_CONFORMANCE.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))

if __name__ == "__main__":
    main()
