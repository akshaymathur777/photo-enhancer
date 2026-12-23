"""Local Windows fresh-install style smoke for Reliclear local Executa.

Extracts the windows-x86_64 zip (as the Agent would), then runs describe /
capabilities / local_enhance / local_remove_bg over JSON-RPC stdin.
"""
from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    ROOT
    / "executas"
    / "photo-enhancer-local"
    / "dist"
    / "photo-enhancer-local-0.1.9-windows-x86_64.zip"
)
EXE = "photo-enhancer-local.exe"
# Agent readiness historically ~50s; onedir cold health must stay under this.
AGENT_HEALTH_BUDGET_S = 45.0


def tiny_png_b64() -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes([255, 0, 0]) * 4 for _ in range(4))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    if not ARCHIVE.is_file():
        print(f"MISSING archive {ARCHIVE}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="reliclear-win-smoke-") as td:
        td_path = Path(td)
        with zipfile.ZipFile(ARCHIVE) as zf:
            zf.extractall(td_path)
        exe = td_path / EXE
        if not exe.is_file():
            print(f"MISSING entrypoint {exe}", file=sys.stderr)
            return 3

        # Separate cold health probe — mirrors Agent install/Repair readiness.
        health_req = (
            json.dumps({"jsonrpc": "2.0", "method": "initialize", "id": 10, "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "health", "id": 11})
            + "\n"
        )
        print(f"RUNNING {exe} ({exe.stat().st_size} bytes)")
        t0 = time.perf_counter()
        health_proc = subprocess.run(
            [str(exe)],
            input=health_req,
            text=True,
            capture_output=True,
            timeout=AGENT_HEALTH_BUDGET_S,
            cwd=td_path,
        )
        health_s = time.perf_counter() - t0
        print(f"COLD_HEALTH_S={health_s:.2f} budget={AGENT_HEALTH_BUDGET_S}")
        if health_proc.returncode != 0:
            print("HEALTH STDERR:", health_proc.stderr[-2000:], file=sys.stderr)
            return 6
        health_ok = False
        for line in health_proc.stdout.splitlines():
            try:
                msg = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            if msg.get("id") == 11 and (msg.get("result") or {}).get("status") == "ready":
                health_ok = True
        if not health_ok:
            print("HEALTH FAIL:", health_proc.stdout[-2000:], file=sys.stderr)
            return 7
        if health_s > AGENT_HEALTH_BUDGET_S:
            print(f"HEALTH TOO SLOW: {health_s:.2f}s > {AGENT_HEALTH_BUDGET_S}s", file=sys.stderr)
            return 8

        b64 = tiny_png_b64()
        reqs = [
            {"jsonrpc": "2.0", "method": "describe", "id": 1},
            {
                "jsonrpc": "2.0",
                "method": "invoke",
                "id": 2,
                "params": {"tool": "ping", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "method": "invoke",
                "id": 3,
                "params": {"tool": "capabilities", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "method": "invoke",
                "id": 4,
                "params": {
                    "tool": "local_enhance",
                    "arguments": {"image_png_b64": b64, "strength": 1.0},
                },
            },
            {
                "jsonrpc": "2.0",
                "method": "invoke",
                "id": 5,
                "params": {
                    "tool": "local_remove_bg",
                    "arguments": {"image_png_b64": b64, "model_key": "lite"},
                },
            },
        ]
        stdin = "\n".join(json.dumps(r) for r in reqs) + "\n"
        proc = subprocess.run(
            [str(exe)],
            input=stdin,
            text=True,
            capture_output=True,
            timeout=300,
            cwd=td_path,
        )
        if proc.returncode != 0:
            print("STDERR:", proc.stderr[-2000:], file=sys.stderr)
            print(f"EXIT {proc.returncode}", file=sys.stderr)
            return 4

        by_id: dict[int, dict] = {}
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in msg:
                by_id[msg["id"]] = msg

        failures = []
        for i in (1, 2, 3, 4, 5):
            msg = by_id.get(i)
            if not msg:
                failures.append(f"missing response id={i}")
                continue
            if "error" in msg:
                failures.append(f"id={i} error={msg['error']}")
                continue
            result = msg.get("result") or {}
            if i == 1:
                tools = [t.get("name") for t in (result.get("tools") or [])]
                print(f"DESCRIBE tools={tools}")
                if "local_enhance" not in tools or "local_remove_bg" not in tools:
                    failures.append(f"describe missing enhance/rembg: {tools}")
            elif i == 4:
                data = (result.get("data") or {}) if isinstance(result, dict) else {}
                out = data.get("image_png_b64") or result.get("image_png_b64")
                ok = bool(result.get("success", True)) and bool(out)
                print(f"ENHANCE ok={ok} b64_len={len(out or '')}")
                if not ok:
                    failures.append(f"enhance failed: {result}")
            elif i == 5:
                data = (result.get("data") or {}) if isinstance(result, dict) else {}
                out = data.get("image_png_b64") or result.get("image_png_b64")
                ok = bool(result.get("success", True)) and bool(out)
                print(f"REMOVE_BG ok={ok} b64_len={len(out or '')}")
                if not ok:
                    failures.append(f"remove_bg failed: {result}")
            else:
                print(f"ID {i} ok keys={list(result.keys())[:8]}")

        if failures:
            print("FAILURES:", *failures, sep="\n- ", file=sys.stderr)
            return 5
        print("WINDOWS_FRESH_SMOKE_PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
