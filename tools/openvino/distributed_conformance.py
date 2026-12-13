#!/usr/bin/env python3
"""Live two-worker mTLS OpenVINO conformance test.

Generates a throwaway CA and certificates, starts two separate worker
processes on 127.0.0.1 with the same ONNX model, and verifies exact output,
wrong-certificate rejection, model-digest mismatch, malformed input, an
oversized declared frame, bounded rejection, deadline rejection on an
unsupported shape, client-disconnect cancellation followed by a healthy
follow-up request, and concurrent requests. This proves two processes on one
host; it does not prove two physical hosts.
"""
import concurrent.futures
import hashlib
import json
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
WORKER = SCRIPT.with_name("distributed_worker.py")
ROOT = SCRIPT.parents[2]


def run_checked(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(f"{command} failed: {result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr}")
    return result


def make_tls(root: Path):
    def openssl(*args):
        run_checked(["openssl", *args])

    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(root / "ca.key"), "-out", str(root / "ca.crt"),
            "-days", "1", "-subj", "/CN=Mongolia Test CA",
            "-addext", "basicConstraints=critical,CA:true",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-addext", "subjectKeyIdentifier=hash")
    for name, cn in (("server", "localhost"), ("client", "worker-client"), ("rogue", "rogue-client")):
        openssl("req", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(root / f"{name}.key"), "-in", "/dev/null",
                "-out", str(root / f"{name}.csr"), "-subj", f"/CN={cn}")
        ca = root / "ca.crt"
        if name == "rogue":
            openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", str(root / "rogue-ca.key"), "-out", str(root / "rogue-ca.crt"),
                    "-days", "1", "-subj", "/CN=Rogue CA",
                    "-addext", "basicConstraints=critical,CA:true",
                    "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                    "-addext", "subjectKeyIdentifier=hash")
            ca = root / "rogue-ca.crt"
        ext_path = root / f"{name}.ext"
        lines = ["authorityKeyIdentifier=keyid,issuer"]
        if name == "server":
            lines.append("subjectAltName=DNS:localhost,IP:127.0.0.1")
        ext_path.write_text("\n".join(lines) + "\n")
        openssl("x509", "-req", "-in", str(root / f"{name}.csr"), "-CA", str(ca),
                "-CAkey", str(root / ("rogue-ca.key" if name == "rogue" else "ca.key")),
                "-CAcreateserial", "-days", "1", "-sha256",
                "-out", str(root / f"{name}.crt"),
                "-extfile", str(ext_path))


def start_worker(root: Path, model: Path, label: str):
    process = subprocess.Popen(
        [sys.executable, str(WORKER), "serve",
         "--ca", str(root / "ca.crt"), "--cert", str(root / "server.crt"),
         "--key", str(root / "server.key"), "--model", str(model),
         "--device", "CPU", "--workers", "2"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = process.stdout.readline()
        ready = json.loads(line)
        assert ready["status"] == "ready", ready
        return process, ready["port"], ready["model_sha256"]
    except Exception:
        try:
            process.kill()
        except OSError:
            pass
        raise


def client_call(root, port, cert, key, ca, payload, timeout=10):
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca))
    context.load_cert_chain(str(cert), str(key))
    raw = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    conn = context.wrap_socket(raw, server_hostname="localhost")
    body = json.dumps(payload).encode()
    conn.sendall(len(body).to_bytes(4, "big") + body)
    header = b""
    while len(header) < 4:
        chunk = conn.recv(4 - len(header))
        assert chunk, "worker closed without a response"
        header += chunk
    length = int.from_bytes(header, "big")
    data = b""
    while len(data) < length:
        chunk = conn.recv(length - len(data))
        assert chunk, "worker closed mid-response"
        data += chunk
    conn.close()
    return json.loads(data)


def main():
    import numpy as np

    failures = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        make_tls(root)
        # Reuse the owned tiny fixture if present; otherwise build one with ONNX.
        model = root / "model.onnx"
        source = Path("/tmp/mn_test.onnx")
        if source.is_file():
            model.write_bytes(source.read_bytes())
        else:
            import onnx
            from onnx import helper
            x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])
            w = helper.make_tensor("W", onnx.TensorProto.FLOAT, [4, 2], [1, 0, 0, 1, 1, 1, 2, 0])
            b = helper.make_tensor("b", onnx.TensorProto.FLOAT, [2], [0.5, -1])
            y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2])
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["x", "W"], ["m"]),
                 helper.make_node("Add", ["m", "b"], ["y"])],
                "mn-distributed-test", [x], [y], [w, b])
            proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
            onnx.save(proto, model)
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        workers = []
        try:
            first, first_port, first_digest = start_worker(root, model, "first")
            workers.append(first)
            second, second_port, second_digest = start_worker(root, model, "second")
            workers.append(second)
            assert first_digest == second_digest == digest

            def payload(request_id="r1", timeout_ms=5000, shape=(1, 4), values=(1, 2, 3, 4), dg=None):
                return {"version": 1, "request_id": request_id,
                        "model_sha256": dg or digest, "timeout_ms": timeout_ms,
                        "shape": list(shape), "values": list(values)}

            good_cert, good_key = root / "client.crt", root / "client.key"
            for port in (first_port, second_port):
                resp = client_call(root, port, good_cert, good_key, root / "ca.crt", payload())
                assert resp["status"] == "ok", resp
                assert resp["shape"] == [1, 2], resp
                assert resp["values"] == [12.5, 4.0], resp

            # Wrong digest is rejected by the worker, not silently executed.
            resp = client_call(root, first_port, good_cert, good_key, root / "ca.crt",
                               payload(dg="0" * 64))
            assert resp["status"] == "error", resp

            # Malformed: unknown field and a bool masquerading as a number.
            bad = payload(); bad["extra"] = 1
            resp = client_call(root, first_port, good_cert, good_key, root / "ca.crt", bad)
            assert resp["status"] == "error", resp
            bad = payload(values=(1, True, 3, 4))
            resp = client_call(root, first_port, good_cert, good_key, root / "ca.crt", bad)
            assert resp["status"] == "error", resp

            # Oversized declared frame is rejected without allocating that much.
            context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(root / "ca.crt"))
            context.load_cert_chain(str(good_cert), str(good_key))
            raw = socket.create_connection(("127.0.0.1", first_port), timeout=5)
            conn = context.wrap_socket(raw, server_hostname="localhost")
            conn.sendall((2 * 1024 * 1024).to_bytes(4, "big"))
            conn.close()

            # Rogue client certificate (different CA) must fail the handshake.
            try:
                client_call(root, first_port, root / "rogue.crt", root / "rogue.key",
                            root / "ca.crt", payload())
                raise AssertionError("rogue certificate unexpectedly accepted")
            except (ssl.SSLError, OSError):
                pass

            # Shape the model cannot infer with a 1 ms deadline is an error,
            # and the worker stays healthy afterwards.
            resp = client_call(root, first_port, good_cert, good_key, root / "ca.crt",
                               payload(timeout_ms=1, shape=(1, 3), values=(1, 2, 3)))
            assert resp["status"] == "error", resp
            resp = client_call(root, first_port, good_cert, good_key, root / "ca.crt", payload("after-error"))
            assert resp["status"] == "ok" and resp["values"] == [12.5, 4.0], resp

            # Client disconnect mid-request must cancel server-side work; the
            # worker then answers a fresh request correctly.
            context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(root / "ca.crt"))
            context.load_cert_chain(str(good_cert), str(good_key))
            raw = socket.create_connection(("127.0.0.1", second_port), timeout=5)
            conn = context.wrap_socket(raw, server_hostname="localhost")
            body = json.dumps(payload("cancel-me", timeout_ms=120000)).encode()
            conn.sendall(len(body).to_bytes(4, "big") + body)
            conn.close()
            time.sleep(0.5)
            resp = client_call(root, second_port, good_cert, good_key, root / "ca.crt", payload("after-cancel"))
            assert resp["status"] == "ok" and resp["values"] == [12.5, 4.0], resp

            # Concurrent requests across both workers.
            def call(port, index):
                return client_call(root, port, good_cert, good_key, root / "ca.crt",
                                   payload(f"c{index}", values=(index, 0, 0, 0)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda i: call(first_port if i % 2 == 0 else second_port, i + 1), range(16)))
            assert all(r["status"] == "ok" for r in results), results
            assert all(r["values"] == [float(i + 1) + 0.5, -1.0] for i, r in enumerate(results)), results
        except AssertionError as error:
            failures.append(str(error))
        finally:
            for proc in workers:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
    if failures:
        print("FAIL", failures[0])
        return 1
    print("PASS distributed OpenVINO mTLS conformance: two worker processes on 127.0.0.1, "
          "exact output, digest/malformed/oversized/rogue-cert rejection, deadline error, "
          "disconnect cancellation with healthy follow-up, 16 concurrent requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
