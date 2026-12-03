"""Generate the repository-owned deterministic operator fixture."""
from hashlib import sha256
from pathlib import Path
from struct import pack
from runtime import COUNT, HEADER

def checkpoint():
    state = 24
    data = bytearray(HEADER)
    for _ in range(COUNT):
        state = (1664525 * state + 1013904223) & 0xffffffff
        data.extend(pack("<f", ((state >> 24) - 128) / 256))
    return bytes(data) + sha256(data).digest()

if __name__ == "__main__":
    Path(__file__).with_name("decoder.mnlm").write_bytes(checkpoint())
