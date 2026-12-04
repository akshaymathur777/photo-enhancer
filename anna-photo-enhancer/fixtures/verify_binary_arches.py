"""Verify Reliclear Executa archives match their platform keys."""
from __future__ import annotations

import struct
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def macho(data: bytes) -> str:
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == 0xFEEDFACF:
        cpu = struct.unpack_from("<I", data, 4)[0]
    elif magic == 0xCFFAEDFE:
        cpu = struct.unpack_from(">I", data, 4)[0]
    else:
        return f"bad-magic-0x{magic:08x}"
    return {0x0100000C: "arm64", 0x01000007: "x86_64"}.get(cpu, f"cpu-0x{cpu:08x}")


def elf(data: bytes) -> str:
    assert data[:4] == b"\x7fELF"
    endian = "little" if data[5] == 1 else "big"
    machine = int.from_bytes(data[18:20], endian)
    return {62: "x86_64", 183: "aarch64"}.get(machine, f"em-{machine}")


def pe(data: bytes) -> str:
    assert data[:2] == b"MZ"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off : pe_off + 4] == b"PE\0\0"
    machine = struct.unpack_from("<H", data, pe_off + 4)[0]
    return {0x8664: "x86_64", 0xAA64: "arm64"}.get(machine, f"pe-0x{machine:04x}")


def extract_bytes(archive: Path, entry: str) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                zf.extract(entry, td_path)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                tf.extract(entry, td_path)
        return (td_path / entry).read_bytes()


CHECKS = [
    (
        ROOT / "executas/photo-enhancer-local/dist/photo-enhancer-local-0.1.7-darwin-arm64.tar.gz",
        "photo-enhancer-local",
        "arm64",
        macho,
    ),
    (
        ROOT / "executas/photo-enhancer-local/dist/photo-enhancer-local-0.1.7-darwin-x86_64.tar.gz",
        "photo-enhancer-local",
        "x86_64",
        macho,
    ),
    (
        ROOT / "executas/photo-enhancer/dist/photo-enhancer-0.1.5-darwin-arm64.tar.gz",
        "photo-enhancer",
        "arm64",
        macho,
    ),
    (
        ROOT / "executas/photo-enhancer/dist/photo-enhancer-0.1.5-darwin-x86_64.tar.gz",
        "photo-enhancer",
        "x86_64",
        macho,
    ),
    (
        ROOT / "executas/photo-enhancer-local/dist/photo-enhancer-local-0.1.7-linux-x86_64.tar.gz",
        "photo-enhancer-local",
        "x86_64",
        elf,
    ),
    (
        ROOT / "executas/photo-enhancer/dist/photo-enhancer-0.1.5-linux-x86_64.tar.gz",
        "photo-enhancer",
        "x86_64",
        elf,
    ),
    (
        ROOT / "executas/photo-enhancer-local/dist/photo-enhancer-local-0.1.7-windows-x86_64.zip",
        "photo-enhancer-local.exe",
        "x86_64",
        pe,
    ),
    (
        ROOT / "executas/photo-enhancer/dist/photo-enhancer-0.1.5-windows-x86_64.zip",
        "photo-enhancer.exe",
        "x86_64",
        pe,
    ),
]


def main() -> int:
    ok = True
    for archive, entry, want, fn in CHECKS:
        got = fn(extract_bytes(archive, entry))
        status = "OK" if got == want else "FAIL"
        if status != "OK":
            ok = False
        print(f"{status} {archive.name}: got={got} want={want}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
