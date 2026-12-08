"""Bounded single-sequence CPU decoder and in-process serving API."""
from array import array
from collections import Counter
from hashlib import sha256
from math import exp, isfinite, sqrt
from pathlib import Path
from struct import unpack
from threading import Lock, BoundedSemaphore
from time import monotonic

WIDTH = 8
CONTEXT = 32
VOCAB = "abcdefgh"
HEADER = b"MNLM\x01\x08\x20\x08"
ROWS = (8, 32, 8, 8, 8, 8, 8, 8, 8)
COUNT = sum(ROWS) * WIDTH
FILE_SIZE = len(HEADER) + 4 * COUNT + 32


def load(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("expected a regular checkpoint")
    with path.open("rb") as handle:
        data = handle.read(FILE_SIZE + 1)
    if (len(data) != FILE_SIZE or data[:8] != HEADER or
            sha256(data[:-32]).digest() != data[-32:]):
        raise ValueError("invalid MNLM profile, size or digest")
    values = unpack(f"<{COUNT}f", data[8:-32])
    if any(not isfinite(x) or abs(x) > 16 for x in values):
        raise ValueError("weight outside numerical limits")
    matrices = []
    offset = 0
    for rows in ROWS:
        matrices.append(tuple(values[i:i + WIDTH] for i in
                              range(offset, offset + rows * WIDTH, WIDTH)))
        offset += rows * WIDTH
    return tuple(matrices)


def project(row, matrix):
    return [sum(x * y for x, y in zip(row, col)) for col in zip(*matrix)]


class Sequence:
    def __init__(self, weights):
        self.weights = weights
        self.keys = array("d")
        self.values = array("d")

    @property
    def cache_bytes(self):
        return (len(self.keys) + len(self.values)) * self.keys.itemsize

    def step(self, token):
        pos = len(self.keys) // WIDTH
        if pos >= CONTEXT or type(token) is not int or not 0 <= token < len(VOCAB):
            raise ValueError("invalid token or context limit")
        emb, positions, q, k, v, out, up, down, head = self.weights
        x = [a + b for a, b in zip(emb[token], positions[pos])]
        query = project(x, q)
        self.keys.extend(project(x, k))
        self.values.extend(project(x, v))
        scores = [sum(a * b for a, b in zip(query, self.keys[i:i + WIDTH])) / sqrt(WIDTH)
                  for i in range(0, len(self.keys), WIDTH)]
        top = max(scores)
        probs = [exp(s - top) for s in scores]
        total = sum(probs)
        att = [sum(p * self.values[i * WIDTH + j] for i, p in enumerate(probs)) / total
               for j in range(WIDTH)]
        hidden = [a + b for a, b in zip(x, project(att, out))]
        scale = sqrt(sum(a * a for a in hidden) / WIDTH + 1e-5)
        norm = [a / scale for a in hidden]
        ff = project([max(0, y) for y in project(norm, up)], down)
        return project([a + b for a, b in zip(norm, ff)], head)


class Busy(Exception):
    pass


class Cancelled(Exception):
    pass


class Service:
    def __init__(self, weights, capacity=1):
        if type(capacity) is not int or not 1 <= capacity <= 16:
            raise ValueError("capacity must be 1..16")
        self.weights = weights
        self.slots = BoundedSemaphore(capacity)
        self._lock = Lock()
        self._counts = Counter()

    def record(self, key):
        with self._lock:
            self._counts[key] += 1

    def metrics(self):
        with self._lock:
            return dict(self._counts)

    def generate(self, prompt, count, *, timeout=2.0, cancel=None):
        if (type(prompt) is not str or type(count) is not int or
                not 1 <= len(prompt) <= CONTEXT or not 1 <= count <= CONTEXT - len(prompt)
                or any(c not in VOCAB for c in prompt)):
            raise ValueError("invalid prompt or output length")
        if type(timeout) not in (float, int) or not 0 <= timeout <= 30:
            raise ValueError("invalid timeout")
        if not self.slots.acquire(blocking=False):
            self.record("busy")
            raise Busy()
        try:
            deadline = monotonic() + timeout
            def check():
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                if monotonic() >= deadline:
                    raise TimeoutError()
            sequence = Sequence(self.weights)
            for c in prompt:
                check()
                logits = sequence.step(VOCAB.index(c))
            result = []
            for i in range(count):
                check()
                token = max(range(WIDTH), key=logits.__getitem__)
                result.append(VOCAB[token])
                if i + 1 < count:
                    logits = sequence.step(token)
            check()
            self.record("completed")
            return "".join(result)
        except (Cancelled, TimeoutError) as err:
            self.record(type(err).__name__)
            raise
        finally:
            self.slots.release()
