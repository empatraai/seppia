#!/usr/bin/env python3
"""Build a Qwen4 per-token logit-bias table for output-script control.

The table is loaded by `seppia serve --logit-bias <file>` and added to the
lm_head logits before sampling. Values <= -100 are hard exclusions.

The vocabulary is read from a GGUF header; no weights are touched. Tokens are
GPT-2 byte-level BPE strings, so they are decoded back to bytes and scanned as
UTF-8. Truncated UTF-8 sequences at the end of a token are completed with
continuation bytes, so a token can never smuggle the first bytes of a banned
codepoint.

Examples:
  python3 tools/qwen4_lang_guard.py --gguf model.gguf --out guard_ru
  python3 tools/qwen4_lang_guard.py --gguf model.gguf --out guard_ru --scripts han,kana,hangul
"""

from __future__ import annotations

import argparse
import array
import json
import struct
import sys
from pathlib import Path
from typing import Iterator

SCRIPT_RANGES = {
    "han": (
        (0x2E80, 0x2EFF),
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xF900, 0xFAFF),
        (0x20000, 0x2FA1F),
    ),
    "kana": ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)),
    "hangul": ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7AF)),
    "bopomofo": ((0x3100, 0x312F), (0x31A0, 0x31BF)),
    "punct": ((0x3000, 0x303F), (0xFF00, 0xFFEF)),
}


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GP2_DEC = _gpt2_byte_decoder()


def decode_bpe_token(raw: str) -> bytes:
    mapped = bytes(_GP2_DEC[ch] for ch in raw if ch in _GP2_DEC)
    if len(mapped) == len(raw):
        return mapped
    return raw.encode("utf-8", "replace")


def read_gguf_vocab(path: Path) -> list[str]:
    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_value(f, value_type: int) -> None:
        if value_type in sizes:
            f.seek(sizes[value_type], 1)
            return
        if value_type == 8:
            read_str(f)
            return
        if value_type == 9:
            element_type, count = struct.unpack("<IQ", f.read(12))
            if element_type == 8:
                for _ in range(count):
                    read_str(f)
            elif element_type in sizes:
                f.seek(sizes[element_type] * count, 1)
            else:
                raise RuntimeError(f"unsupported GGUF array element type {element_type}")
            return
        raise RuntimeError(f"unsupported GGUF value type {value_type}")

    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{path}: not a GGUF file")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version < 3:
            raise RuntimeError(f"{path}: GGUF version {version} is too old")
        for _ in range(kv_count):
            key = read_str(f)
            value_type = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.tokens":
                element_type, count = struct.unpack("<IQ", f.read(12))
                if element_type != 8:
                    raise RuntimeError(f"{path}: tokenizer.ggml.tokens is not a string array")
                return [read_str(f) for _ in range(count)]
            skip_value(f, value_type)
    raise RuntimeError(f"{path}: tokenizer.ggml.tokens is missing")


def utf8_codepoints(data: bytes) -> Iterator[int]:
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b < 0x80:
            yield b
            i += 1
            continue
        if 0xC2 <= b <= 0xDF:
            need = 2
        elif 0xE0 <= b <= 0xEF:
            need = 3
        elif 0xF0 <= b <= 0xF4:
            need = 4
        else:
            i += 1
            continue
        chunk = data[i : i + need]
        if len(chunk) < need:
            chunk = chunk + b"\x80" * (need - len(chunk))
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError:
            i += 1
            continue
        if text:
            yield ord(text[0])
        i += need


def in_ranges(cp: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def build_table(vocab: list[str], scripts: tuple[str, ...], value: float):
    ranges = tuple(r for name in scripts for r in SCRIPT_RANGES[name])
    bias = array.array("f", [0.0]) * len(vocab)
    stats = {name: 0 for name in scripts}
    banned: list[int] = []
    samples: list[str] = []

    for token_id, raw in enumerate(vocab):
        data = decode_bpe_token(raw)
        hit = None
        for cp in utf8_codepoints(data):
            for name in scripts:
                if in_ranges(cp, SCRIPT_RANGES[name]):
                    hit = name
                    break
            if hit is not None:
                break
        if hit is None:
            continue
        bias[token_id] = value
        stats[hit] += 1
        banned.append(token_id)
        if len(samples) < 12:
            samples.append(data.decode("utf-8", "replace"))

    return bias, stats, banned, samples


def save(bias, stats, banned, samples, out_prefix: Path, scripts: tuple[str, ...]) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    binary = array.array("f", bias)
    if sys.byteorder != "little":
        binary.byteswap()
    with out_prefix.with_suffix(".f32").open("wb") as f:
        binary.tofile(f)

    with out_prefix.with_suffix(".txt").open("w", encoding="utf-8") as f:
        f.write(",".join(f"{i}:-100" for i in banned))

    meta = {
        "vocab": len(bias),
        "scripts": list(scripts),
        "banned": len(banned),
        "by_script": stats,
        "samples": samples,
        "f32": str(out_prefix.with_suffix(".f32")),
        "txt": str(out_prefix.with_suffix(".txt")),
    }
    out_prefix.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"{out_prefix}.f32: banned {len(banned)} of {len(bias)} tokens "
        f"({', '.join(f'{k}={v}' for k, v in stats.items())})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="Qwen4 GGUF file (header only is read)")
    ap.add_argument("--out", required=True, help="output prefix, e.g. guard_ru")
    ap.add_argument(
        "--scripts",
        default="han",
        help="comma-separated scripts to ban: " + ",".join(SCRIPT_RANGES),
    )
    ap.add_argument("--value", type=float, default=-100.0, help="bias value (default: -100)")
    args = ap.parse_args()

    scripts = tuple(s.strip() for s in args.scripts.split(",") if s.strip())
    unknown = [s for s in scripts if s not in SCRIPT_RANGES]
    if unknown:
        ap.error(f"unknown script(s): {', '.join(unknown)}")
    if args.value > 0.0:
        ap.error("--value must be negative")

    vocab = read_gguf_vocab(Path(args.gguf))
    bias, stats, banned, samples = build_table(vocab, scripts, args.value)
    save(bias, stats, banned, samples, Path(args.out), scripts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())