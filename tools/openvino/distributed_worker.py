#!/usr/bin/env python3
"""Bounded mutual-TLS OpenVINO inference worker and coordinator client.

Single-input/single-output float32 model v1. The model path, device, and TLS
credentials are configured by the worker operator at startup; clients never
supply a model path, device, or URL. Requests are length-prefixed JSON with a
strict schema, a model digest that must match the loaded model, and a deadline
propagated to asynchronous inference and cancelled on disconnect.
"""
import argparse
import hashlib
import json
import math
import select
import socket
import ssl
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openvino as ov

VERSION = 1
MAX_MESSAGE_BYTES = 1 << 20
MAX_ELEMENTS = 1_000_000
MAX_RANK = 8
REQUEST_KEYS = {"version", "request_id", "model_sha256", "timeout_ms", "shape", "values"}


class Reject(Exception):
    pass


def model_digest(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    bin_path = path.with_suffix(".bin")
    if path.suffix == ".xml" and bin_path.is_file():
        digest.update(bin_path.read_bytes())
    return digest.hexdigest()


def recv_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise Reject("connection closed")
        data.extend(chunk)
    return bytes(data)


def send_frame(sock, value):
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > MAX_MESSAGE_BYTES:
        raise Reject("response too large")
    sock.sendall(len(payload).to_bytes(4, "big") + payload)


def read_frame(sock):
    header = recv_exact(sock, 4)
    length = int.from_bytes(header, "big")
    if length == 0 or length > MAX_MESSAGE_BYTES:
        raise Reject("invalid message length")
    return recv_exact(sock, length)


def validate(request, expected_digest):
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        raise Reject("invalid request fields")
    if request["version"] != VERSION:
        raise Reject("unsupported version")
    if not isinstance(request["request_id"], str) or not 1 <= len(request["request_id"]) <= 128:
        raise Reject("invalid request_id")
    if request["model_sha256"] != expected_digest:
        raise Reject("model digest mismatch")
    timeout = request["timeout_ms"]
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= 120_000:
        raise Reject("invalid timeout_ms")
    shape = request["shape"]
    if not isinstance(shape, list) or not 1 <= len(shape) <= MAX_RANK:
        raise Reject("invalid rank")
    if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape):
        raise Reject("invalid shape dimension")
    count = math.prod(shape)
    if count > MAX_ELEMENTS:
        raise Reject("shape exceeds element budget")
    values = request["values"]
    if not isinstance(values, list) or len(values) != count:
        raise Reject("values length mismatch")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise Reject("non-finite or invalid value")
    return shape, np.asarray(values, dtype=np.float32)


class Worker:
    def __init__(self, model_path, device, digest):
        self.compiled = ov.Core().compile_model(str(model_path), device)
        self.device = device
        self.digest = digest
        inputs = self.compiled.inputs
        outputs = self.compiled.outputs
        if len(inputs) != 1 or len(outputs) != 1:
            raise SystemExit("v1 requires exactly one input and one output")
        self.input_type = inputs[0].element_type
        if self.input_type != ov.Type.f32:
            raise SystemExit("v1 requires float32 input")

    def infer(self, shape, values, deadline, cancel_event):
        request = self.compiled.create_infer_request()
        request.set_input_tensor(ov.Tensor(np.asarray(values).reshape(shape)))
        request.start_async()
        while not request.wait_for(10):
            if cancel_event.is_set() or time.monotonic() >= deadline:
                request.cancel()
                request.wait()
                raise Reject("request cancelled or deadline exceeded")
        data = np.asarray(request.get_output_tensor().data, dtype=np.float32)
        if data.size > MAX_ELEMENTS:
            raise Reject("output exceeds element budget")
        return data.shape, data.flatten().tolist()

    def handle(self, conn):
        cancel_event = threading.Event()
        watcher_done = threading.Event()

        def watch_disconnect():
            # One request per connection: after the request is read, any
            # readability on the raw socket means the peer closed or sent
            # unexpected bytes. select() on the fd never competes with the
            # TLS stream read by the handler thread.
            while not watcher_done.is_set() and not cancel_event.is_set():
                try:
                    ready, _, _ = select.select([conn], [], [], 0.05)
                except (OSError, ValueError):
                    cancel_event.set()
                    return
                if ready:
                    cancel_event.set()
                    return

        watcher = threading.Thread(target=watch_disconnect, daemon=True)
        try:
            raw = read_frame(conn)
            request = json.loads(raw.decode())
            shape, values = validate(request, self.digest)
            deadline = time.monotonic() + request["timeout_ms"] / 1000.0
            watcher.start()
            try:
                out_shape, out_values = self.infer(shape, values, deadline, cancel_event)
            finally:
                watcher_done.set()
            send_frame(conn, {
                "version": VERSION,
                "request_id": request["request_id"],
                "status": "ok",
                "shape": list(out_shape),
                "values": [float(v) for v in out_values],
            })
        except Reject as error:
            try:
                send_frame(conn, {"version": VERSION, "status": "error", "error": str(error)})
            except (OSError, ssl.SSLError):
                pass
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError) as error:
            try:
                send_frame(conn, {"version": VERSION, "status": "error", "error": f"malformed request: {error}"})
            except (OSError, ssl.SSLError):
                pass
        except Exception as error:  # native/runtime failures must not kill the worker
            try:
                send_frame(conn, {"version": VERSION, "status": "error", "error": f"inference failed: {type(error).__name__}"})
            except (OSError, ssl.SSLError):
                pass
        finally:
            watcher_done.set()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()


def serve(args):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(args.cert, args.key)
    context.load_verify_locations(cafile=args.ca)
    context.verify_mode = ssl.CERT_REQUIRED
    model_path = Path(args.model)
    digest = model_digest(model_path)
    worker = Worker(model_path, args.device, digest)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(16)
    print(json.dumps({"status": "ready", "device": args.device, "model_sha256": digest,
                      "port": server.getsockname()[1]}), flush=True)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        while True:
            conn, _ = server.accept()
            conn.settimeout(5)
            try:
                tls_conn = context.wrap_socket(conn, server_side=True)
            except (ssl.SSLError, OSError):
                conn.close()
                continue
            pool.submit(worker.handle, tls_conn)
    except KeyboardInterrupt:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        server.close()


def client_context(args):
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=args.ca)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.load_cert_chain(args.cert, args.key)
    return context


def call_once(args, shape, values, timeout_ms, model_sha):
    timeout_s = timeout_ms / 1000.0
    raw = socket.create_connection((args.host, args.port), timeout=timeout_s)
    conn = client_context(args).wrap_socket(raw, server_hostname=args.server_name)
    conn.settimeout(timeout_s)
    send_frame(conn, {
        "version": VERSION,
        "request_id": args.request_id,
        "model_sha256": model_sha,
        "timeout_ms": timeout_ms,
        "shape": shape,
        "values": values,
    })
    try:
        response = json.loads(read_frame(conn).decode())
    finally:
        conn.close()
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    # Each subcommand carries its own TLS options.
    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("--ca", required=True)
    serve_parser.add_argument("--cert", required=True)
    serve_parser.add_argument("--key", required=True)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=0)
    serve_parser.add_argument("--model", required=True)
    serve_parser.add_argument("--device", default="CPU")
    serve_parser.add_argument("--workers", type=int, default=2)
    call_parser = sub.add_parser("call")
    call_parser.add_argument("--ca", required=True)
    call_parser.add_argument("--cert", required=True)
    call_parser.add_argument("--key", required=True)
    call_parser.add_argument("--host", default="127.0.0.1")
    call_parser.add_argument("--port", type=int, required=True)
    call_parser.add_argument("--server-name", default="localhost")
    call_parser.add_argument("--request-id", default="req-1")
    call_parser.add_argument("--model-sha256", required=True)
    call_parser.add_argument("--timeout-ms", type=int, default=5000)
    call_parser.add_argument("--shape", required=True, help="comma-separated dimensions")
    call_parser.add_argument("--values", required=True, help="comma-separated numbers")
    args = parser.parse_args()
    if args.command == "serve":
        if not 1 <= args.workers <= 8:
            parser.error("--workers must be between 1 and 8")
        serve(args)
        return 0
    if args.command == "call":
        shape = [int(part) for part in args.shape.split(",") if part]
        values = [float(part) for part in args.values.split(",") if part]
        response = call_once(args, shape, values, args.timeout_ms, args.model_sha256)
        print(json.dumps(response))
        return 0 if response.get("status") == "ok" else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
