"""Thorough offline Executa suite for Option A (mock-image) + error paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = str(ROOT / "executas" / "photo-enhancer")
MOCK = str(ROOT / "fixtures" / "image-mocks.jsonl")


def run(args: list[str]) -> tuple[int, dict | None, str]:
    cmd = ["anna-app", "executa", "dev", "--dir", DIR, "--json", *args]
    p = subprocess.run(cmd, capture_output=True, text=True, shell=True, cwd=ROOT)
    blob = (p.stdout or "") + (p.stderr or "")
    lines = [ln for ln in blob.splitlines() if ln.strip().startswith("{")]
    parsed = None
    if lines:
        try:
            parsed = json.loads(lines[-1])
        except json.JSONDecodeError:
            parsed = None
    return p.returncode, parsed, blob


def expect(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        raise AssertionError(name)


def main() -> int:
    failures = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failures
        try:
            expect(name, cond, detail)
        except AssertionError:
            failures += 1

    plugin_src = (ROOT / "executas" / "photo-enhancer" / "photo_enhancer_plugin.py").read_text(
        encoding="utf-8"
    )
    check(
        "edit pins fal-ai/nano-banana-2",
        'EDIT_MODEL = "fal-ai/nano-banana-2"' in plugin_src
        and '"model": EDIT_MODEL' in plugin_src,
    )

    data = None
    code = 1
    for _ in range(3):
        code, data, _ = run(["--describe"])
        if code == 0 and data and (data.get("tools") or []):
            break
    check("describe", code == 0 and data is not None and "tools" in (data or {}))
    tools = {t["name"] for t in (data or {}).get("tools", [])}
    check(
        "describe tools",
        tools >= {"ping", "list_modes", "enhance_photo", "remove_background", "remove_object"},
        str(sorted(tools)),
    )
    check("describe v2 image.edit cap", (data or {}).get("client_capabilities", {}).get("image.edit") is True)

    code, data, _ = run(["--health"])
    check("health", code == 0 and (data or {}).get("status") == "ready")

    code, data, _ = run(["--invoke", "ping", "--args", "{}", "--no-image"])
    check("ping", code == 0 and (data or {}).get("success") is True)

    code, data, _ = run(["--invoke", "list_modes", "--args", "{}", "--no-image"])
    modes = ((data or {}).get("data") or {}).get("modes") or []
    mode_ids = {m.get("id") for m in modes}
    expected = {
        "enhance",
        "remove_bg",
        "crop",
        "rotate",
        "adjust",
        "sharpen",
        "denoise",
        "restore",
        "looks",
        "blur",
        "vignette",
        "grain",
        "prism",
    }
    check("list_modes count", code == 0 and len(modes) >= 13, str(modes))
    check("list_modes shipped ids", expected.issubset(mode_ids), str(mode_ids))
    deferred = ((data or {}).get("data") or {}).get("deferred") or []
    check("list_modes deferred includes remove_object", "remove_object" in deferred, str(deferred))
    ui_hint = str(((data or {}).get("data") or {}).get("ui_hint") or "")
    preferred = ((data or {}).get("data") or {}).get("preferred_action") or {}
    check("list_modes ui_hint open_app_view", "open_app_view" in ui_hint, ui_hint)
    check(
        "list_modes preferred_action open_app_view",
        preferred.get("name") == "open_app_view"
        and (preferred.get("arguments") or {}).get("view") == "main",
        str(preferred),
    )

    cases = [
        (
            "enhance_photo",
            {"image_url": "https://example.com/a.png"},
            "mock-enhance",
            "Enhance this photograph",
        ),
        (
            "remove_background",
            {"image_url": "https://example.com/a.png"},
            "mock-remove-bg",
            "Remove the background",
        ),
    ]
    for tool, args, model, needle in cases:
        code, data, raw = run(
            ["--invoke", tool, "--args", json.dumps(args), "--mock-image", MOCK]
        )
        ok = (
            code == 0
            and (data or {}).get("success") is True
            and ((data or {}).get("data") or {}).get("model") == model
            and needle in (((data or {}).get("data") or {}).get("prompt") or "")
        )
        check(f"invoke {tool} mock", ok, f"model={((data or {}).get('data') or {}).get('model')} raw_tail={raw[-200:]}")

    code, data, _ = run(
        ["--invoke", "enhance_photo", "--args", json.dumps({"image_url": ""}), "--mock-image", MOCK]
    )
    check("enhance empty url", code == 0 and (data or {}).get("success") is False)

    code, data, _ = run(
        [
            "--invoke",
            "remove_object",
            "--args",
            json.dumps({"image_url": "https://x", "what_to_remove": "watermark"}),
            "--mock-image",
            MOCK,
        ]
    )
    err = str((data or {}).get("error") or "")
    check(
        "remove_object unavailable in release",
        code == 0
        and (data or {}).get("success") is False
        and "not available" in err.lower()
        and "desktop-only" in err.lower(),
        err,
    )
    # Re-describe for tool copy alignment with App UI.
    _, desc, _ = run(["--describe"])
    by_name = {t["name"]: t for t in (desc or {}).get("tools", [])}
    enh_desc = (by_name.get("enhance_photo") or {}).get("description") or ""
    check(
        "enhance_photo mentions App UI",
        "open_app_view" in enh_desc or "App UI" in enh_desc,
        enh_desc,
    )
    lm_desc = (by_name.get("list_modes") or {}).get("description") or ""
    check("list_modes describe nudges open_app_view", "open_app_view" in lm_desc, lm_desc)
    ro_desc = (by_name.get("remove_object") or {}).get("description") or ""
    check("remove_object describe is honest", "not available" in ro_desc.lower(), ro_desc)

    code, data, blob = run(
        [
            "--invoke",
            "enhance_photo",
            "--args",
            json.dumps({"image_url": "https://example.com/a.png"}),
            "--no-image",
        ]
    )
    check("enhance denied without image", code != 0 or (data or {}).get("success") is False, blob[-180:])

    code, data, _ = run(["--invoke", "nope", "--args", "{}", "--no-image"])
    check("unknown tool", code == 0 and (data or {}).get("success") is False)

    # Option B local classical present?
    local = ROOT / "executas" / "photo-enhancer-local" / "photo_enhancer_local_plugin.py"
    check("option B plugin file exists", local.is_file(), str(local))

    print()
    print(f"executa suite failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
