#!/usr/bin/env python3
"""Write a tiny GGUF v2 file that `tpt-serve` can load, for the chat example.

The file has a tokenizer and model hyper-parameters but NO tensors, so it is
not a language model: its completions are placeholder tokens. It exists so the
serving pipeline (load -> tokenize -> generate -> respond) can be run and
checked without downloading a multi-gigabyte model.

    python make_fixture.py tiny.gguf
"""

import struct
import sys

# GGUF value type ids.
UINT32, BOOL, STRING, ARRAY = 4, 7, 8, 9

KV = [
    ("general.architecture", STRING, "llama3"),
    ("llm.context_length", UINT32, 64),
    ("llm.embedding_length", UINT32, 64),
    ("llm.attention.head_count", UINT32, 4),
    ("llm.attention.head_count_kv", UINT32, 2),
    ("llm.feed_forward_length", UINT32, 128),
    ("llm.block_count", UINT32, 2),
    ("tokenizer.ggml.model", STRING, "llama"),
    ("tokenizer.ggml.tokens", ARRAY, ["the", "cat", "hello", "world"]),
    ("tokenizer.ggml.merges", ARRAY, []),
    ("tokenizer.ggml.bos_token_id", UINT32, 0),
    ("tokenizer.ggml.eos_token_id", UINT32, 0),
    ("tokenizer.ggml.unknown_token_id", UINT32, 0),
    ("tokenizer.ggml.add_bos_token", BOOL, False),
    ("tokenizer.ggml.add_eos_token", BOOL, False),
]


def gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def encode_value(vtype: int, value) -> bytes:
    if vtype == UINT32:
        return struct.pack("<I", value)
    if vtype == BOOL:
        return struct.pack("<B", 1 if value else 0)
    if vtype == STRING:
        return gguf_string(value)
    if vtype == ARRAY:
        # Arrays of strings only, which is all the fixture needs.
        body = struct.pack("<IQ", STRING, len(value))
        return body + b"".join(gguf_string(v) for v in value)
    raise ValueError(f"unsupported GGUF type {vtype}")


def build() -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 2)  # version
    out += struct.pack("<Q", 0)  # tensor_count
    out += struct.pack("<Q", len(KV))
    for key, vtype, value in KV:
        out += gguf_string(key)
        out += struct.pack("<I", vtype)
        out += encode_value(vtype, value)
    return bytes(out)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(sys.argv[1], "wb") as f:
        f.write(build())
    print(f"wrote {sys.argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
