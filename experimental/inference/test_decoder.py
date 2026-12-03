from hashlib import sha256
from pathlib import Path
import os
import random
import struct
import subprocess
import tempfile
import threading
import unittest

import numpy as np
from fixture import checkpoint
from runtime import Busy, Cancelled, CONTEXT, Sequence, Service, load

MODEL = Path(__file__).with_name("decoder.mnlm")


def reference(tokens, weights):
    e, p, q, k, v, out, up, down, head = map(np.asarray, weights)
    x = e[tokens] + p[:len(tokens)]
    scores = (x @ q) @ (x @ k).T / np.sqrt(x.shape[1])
    scores[np.triu_indices(len(tokens), 1)] = -np.inf
    attention = np.exp(scores - scores.max(axis=1, keepdims=True))
    hidden = x + ((attention / attention.sum(axis=1, keepdims=True)) @ (x @ v)) @ out
    norm = hidden / np.sqrt(np.mean(hidden ** 2, axis=1, keepdims=True) + 1e-5)
    return (norm + np.maximum(norm @ up, 0) @ down) @ head


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.w = load(MODEL)

    def test_fixture(self):
        self.assertEqual(checkpoint(), MODEL.read_bytes())

    def test_mask_cache_and_limits(self):
        rng = random.Random(24)
        for n in (1, 2, 7, 17, CONTEXT):
            tokens = [rng.randrange(8) for _ in range(n)]
            seq = Sequence(self.w)
            actual = [seq.step(t) for t in tokens]
            np.testing.assert_allclose(actual, reference(tokens, self.w), rtol=1e-12, atol=1e-12)
            self.assertEqual(seq.cache_bytes, 128 * n)
        with self.assertRaises(ValueError):
            seq.step(0)

    def test_generation(self):
        service = Service(self.w)
        tokens = [0, 1, 2]
        for _ in range(8):
            tokens.append(int(reference(tokens, self.w)[-1].argmax()))
        expected = "".join("abcdefgh"[i] for i in tokens[3:])
        self.assertEqual(expected, "agafbaff")
        self.assertEqual(service.generate("abc", 8), expected)

    def test_reject_models(self):
        good = MODEL.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            payload = good[:8] + struct.pack("<f", float("nan")) + good[12:-32]
            for data in (good[:-1], good + b"x", bytes(len(good)), payload + sha256(payload).digest()):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    load(path)

    def test_admission_and_cleanup(self):
        service = Service(self.w)
        entered, resume = threading.Event(), threading.Event()
        class Gate:
            def is_set(self):
                entered.set()
                return resume.wait(2)
        errors = []
        def request():
            try:
                service.generate("a", 1, cancel=Gate())
            except Cancelled:
                errors.append("cancelled")
        thread = threading.Thread(target=request)
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            with self.assertRaises(Busy):
                service.generate("b", 2)
        finally:
            resume.set()
            thread.join()
        self.assertEqual(errors, ["cancelled"])
        with self.assertRaises(TimeoutError):
            service.generate("a", 1, timeout=0)
        service.generate("b", 2)
        self.assertEqual(service.metrics(), dict(busy=1, Cancelled=1, TimeoutError=1, completed=1))

    def test_invalid_requests(self):
        service = Service(self.w)
        for prompt, n in (("", 1), ("xx", 1), ("a", 0), ("a", 32), ("a"*32, 1)):
            with self.assertRaises(ValueError):
                service.generate(prompt, n)

    @unittest.skipUnless(os.getenv("MN_TEST_COMPILER"), "mn executable required")
    def test_mongolia_query_projection(self):
        row = np.array(self.w[0][1]) + self.w[1][0]
        matrix = self.w[2]
        expr = f"{[row.tolist()]} @ {[list(r) for r in matrix]}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projection.mn"
            for fn, output in (("fn", "print"), ("функц", "хэвлэх")):
                path.write_text(f"{fn} main(){{{output}({expr});}}", encoding="utf8")
                for backend in ("vm", "interpreter"):
                    import json
                    result = subprocess.check_output([os.environ["MN_TEST_COMPILER"], "run",
                                                      path, "--backend", backend], text=True)
                    np.testing.assert_allclose(json.loads(result)[0], row @ matrix, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
