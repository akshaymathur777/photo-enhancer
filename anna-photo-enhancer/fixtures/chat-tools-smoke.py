"""Smoke Agent chat tools on the frozen Windows local Executa."""
from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    ROOT
    / "executas"
    / "photo-enhancer-local"
    / "dist"
    / "photo-enhancer-local-0.1.7-windows-x86_64.zip"
)


def tiny_png_b64() -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes([255, 128, 64]) * 8 for _ in range(8))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    if not ARCHIVE.is_file():
        print(f"MISSING {ARCHIVE}", file=sys.stderr)
        return 2
    b64 = tiny_png_b64()
    reqs = [
        {"jsonrpc": "2.0", "method": "describe", "id": 1},
        {
            "jsonrpc": "2.0",
            "method": "invoke",
            "id": 2,
            "params": {
                "tool": "local_adjust",
                "arguments": {
                    "image_png_b64": b64,
                    "brightness": 1.1,
                    "contrast": 1.05,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "method": "invoke",
            "id": 3,
            "params": {
                "tool": "local_style",
                "arguments": {"image_png_b64": b64, "preset": "vivid"},
            },
        },
        {
            "jsonrpc": "2.0",
            "method": "invoke",
            "id": 4,
            "params": {
                "tool": "local_denoise",
                "arguments": {"image_png_b64": b64},
            },
        },
    ]
    with tempfile.TemporaryDirectory(prefix="chat-tools-") as td:
        td_path = Path(td)
        with zipfile.ZipFile(ARCHIVE) as zf:
            zf.extractall(td_path)
        exe = td_path / "photo-enhancer-local.exe"
        proc = subprocess.run(
            [str(exe)],
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            text=True,
            capture_output=True,
            timeout=180,
            cwd=td_path,
        )
        print("exit", proc.returncode)
        by: dict[int, dict] = {}
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in msg:
                by[msg["id"]] = msg
        tools = [
            t.get("name")
            for t in ((by.get(1) or {}).get("result") or {}).get("tools") or []
        ]
        print("tools", tools)
        failures = []
        for i, name in [
            (2, "local_adjust"),
            (3, "local_style"),
            (4, "local_denoise"),
        ]:
            msg = by.get(i) or {}
            if "error" in msg:
                print(f"{name} FAIL", msg["error"])
                failures.append(name)
                continue
            result = msg.get("result") or {}
            data = result.get("data") or {}
            out = data.get("image_png_b64") or result.get("image_png_b64")
            ok = bool(out)
            print(f"{name} ok={ok} len={len(out or '')} success={result.get('success')}")
            if not ok:
                failures.append(name)
        if proc.returncode != 0:
            print("STDERR", proc.stderr[-1500:], file=sys.stderr)
            return 4
        if failures:
            print("FAILURES", failures)
            return 5
        print("CHAT_TOOLS_SMOKE_PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
