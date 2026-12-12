"""Optional GenAI sidecar for locally supplied, trusted OpenVINO LLM exports."""
import argparse
import importlib
import sys
from pathlib import Path
from typing import Any


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("prompt")
    p.add_argument("--device", default="CPU")
    p.add_argument("--max-new-tokens", type=int, default=32)
    args = p.parse_args()
    if not 1 <= args.max_new_tokens <= 256 or len(args.prompt.encode()) > 8192:
        p.error("prompt or generation length exceeds local request limit")
    if not args.model.is_dir():
        p.error("expected a local model directory")
    openvino: Any = importlib.import_module("openvino")
    openvino_genai: Any = importlib.import_module("openvino_genai")
    if args.device not in openvino.Core().available_devices:
        p.error("requested device unavailable")
    pipeline = openvino_genai.LLMPipeline(str(args.model.resolve()), args.device)
    print(pipeline.generate(args.prompt, do_sample=False, max_new_tokens=args.max_new_tokens))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ImportError) as e:
        sys.exit(str(e))
