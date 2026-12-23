"""Option B — local classical Photo Enhancer Executa (CPU OpenCV/PIL; optional rembg)."""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

import classical_ops as ops

# User-visible protocol name — never the minted tool_id (contains handle).
NAME = "photo-enhancer-local"
VERSION = "0.1.9"

_LOOK_ENUM = sorted(ops.list_looks())

MANIFEST = {
    "display_name": "Photo Enhancer Local",
    "version": VERSION,
    "protocolVersion": "2.0",
    "tools": [
        {
            "name": "ping",
            "description": "Smoke-test method for the local classical Executa.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "local_enhance",
            "description": "Classical CPU enhance (color/contrast/sharpen). Pass image_png_b64.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "strength": {"type": "number", "default": 1.0},
                },
                "required": ["image_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "local_adjust",
            "description": (
                "PIL adjust: brightness/contrast/saturation/exposure/sharpness. "
                "Pass image_png_b64; factors default to 1.0 (no change)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "brightness": {"type": "number", "default": 1.0},
                    "contrast": {"type": "number", "default": 1.0},
                    "saturation": {"type": "number", "default": 1.0},
                    "exposure": {"type": "number", "default": 1.0},
                    "sharpness": {"type": "number", "default": 1.0},
                },
                "required": ["image_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "local_style",
            "description": (
                "Apply a classical Look preset (cinematic, vintage, vivid, …). "
                "Pass image_png_b64 and style."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "style": {
                        "type": "string",
                        "enum": _LOOK_ENUM,
                        "default": "cinematic",
                    },
                },
                "required": ["image_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "local_denoise",
            "description": "Denoise (OpenCV NLMeans when present, else PIL median). Pass image_png_b64.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "strength": {"type": "integer", "default": 10},
                },
                "required": ["image_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "local_inpaint",
            "description": "OpenCV TELEA/NS inpaint. Pass RGB image + mask as PNG base64.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "mask_png_b64": {"type": "string"},
                    "method": {"type": "string", "enum": ["telea", "ns"], "default": "telea"},
                },
                "required": ["image_png_b64", "mask_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "local_remove_bg",
            "description": "Background removal via baked u2netp + onnxruntime. Pass image_png_b64.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_png_b64": {"type": "string"},
                    "model_key": {
                        "type": "string",
                        "enum": ["lite", "general", "portrait"],
                        "default": "lite",
                    },
                },
                "required": ["image_png_b64"],
                "additionalProperties": False,
            },
        },
        {
            "name": "capabilities",
            "description": "Report which local classical backends are importable on this host.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    ],
}


def _capabilities() -> dict[str, Any]:
    caps = {
        "enhance": True,
        "adjust": True,
        "style_looks": True,
        # PIL median fallback always available; OpenCV NLMeans when present.
        "denoise": True,
        "inpaint_opencv": False,
        "remove_bg_rembg": False,
        "looks": ops.list_looks(),
        "cuda": False,
        "notes": "Option B classical path. Slim Agent freeze: u2netp via onnxruntime; OpenCV optional.",
    }
    try:
        import cv2  # noqa: F401

        caps["inpaint_opencv"] = True
        caps["denoise_engine"] = "opencv"
    except Exception as e:  # noqa: BLE001
        caps["opencv_error"] = str(e)
        caps["denoise_engine"] = "pil_median"
    try:
        import onnxruntime  # noqa: F401

        if any(p.is_file() for p in ops.bundled_u2netp_candidates()):
            caps["remove_bg_rembg"] = True
            caps["remove_bg_engine"] = "u2netp_onnx"
    except Exception as e:  # noqa: BLE001
        caps["onnx_error"] = str(e)
    if not caps["remove_bg_rembg"]:
        try:
            import rembg  # noqa: F401

            caps["remove_bg_rembg"] = True
            caps["remove_bg_engine"] = "rembg"
        except Exception as e:  # noqa: BLE001
            caps["rembg_error"] = str(e)
    try:
        import torch

        caps["cuda"] = bool(torch.cuda.is_available())
        caps["torch"] = torch.__version__
    except Exception:
        pass
    return caps


def invoke(method: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if method == "ping":
            return {"success": True, "data": {"pong": True, "version": VERSION, "track": "B"}}

        if method == "capabilities":
            return {"success": True, "data": _capabilities()}

        if method == "local_enhance":
            b64 = (args.get("image_png_b64") or "").strip()
            if not b64:
                return {"success": False, "error": "image_png_b64 required"}
            strength = float(args.get("strength", 1.0))
            img = ops.cap_longest_edge(ops.decode_image_b64(b64))
            out = ops.auto_enhance(img, strength=strength)
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "classical_enhance", "strength": strength}),
            }

        if method == "local_adjust":
            b64 = (args.get("image_png_b64") or "").strip()
            if not b64:
                return {"success": False, "error": "image_png_b64 required"}
            params = {
                "brightness": float(args.get("brightness", 1.0)),
                "contrast": float(args.get("contrast", 1.0)),
                "saturation": float(args.get("saturation", 1.0)),
                "exposure": float(args.get("exposure", 1.0)),
                "sharpness": float(args.get("sharpness", 1.0)),
            }
            img = ops.decode_image_b64(b64)
            out = ops.adjust_image(img, **params)
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "classical_adjust", **params}),
            }

        if method == "local_style":
            b64 = (args.get("image_png_b64") or "").strip()
            if not b64:
                return {"success": False, "error": "image_png_b64 required"}
            style = str(args.get("style") or "cinematic")
            img = ops.decode_image_b64(b64)
            out = ops.apply_look(img, style=style)
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "classical_style", "style": style}),
            }

        if method == "local_denoise":
            b64 = (args.get("image_png_b64") or "").strip()
            if not b64:
                return {"success": False, "error": "image_png_b64 required"}
            strength = int(args.get("strength", 10))
            img = ops.decode_image_b64(b64)
            out = ops.denoise(img, strength=strength)
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "opencv_denoise", "strength": strength}),
            }

        if method == "local_inpaint":
            ib = (args.get("image_png_b64") or "").strip()
            mb = (args.get("mask_png_b64") or "").strip()
            if not ib or not mb:
                return {"success": False, "error": "image_png_b64 and mask_png_b64 required"}
            method_name = (args.get("method") or "telea").lower()
            img = ops.decode_image_b64(ib)
            mask = ops.decode_image_b64(mb)
            out = ops.inpaint_opencv(img, mask, method=method_name)
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "opencv_inpaint", "method": method_name}),
            }

        if method == "local_remove_bg":
            b64 = (args.get("image_png_b64") or "").strip()
            if not b64:
                return {"success": False, "error": "image_png_b64 required"}
            model_key = args.get("model_key") or "lite"
            img = ops.cap_longest_edge(ops.decode_image_b64(b64))
            out = ops.remove_bg_rembg(img, model_key=str(model_key))
            return {
                "success": True,
                "data": ops.result_payload(out, {"engine": "rembg", "model_key": model_key}),
            }

        return {"success": False, "error": f"unknown method: {method}"}
    except Exception as e:  # noqa: BLE001
        return {
            "success": False,
            "error": str(e),
            "trace": traceback.format_exc(limit=6),
        }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            method = req.get("method")
            if method == "describe":
                result: Any = MANIFEST
            elif method == "initialize":
                result = {
                    "protocolVersion": "2.0",
                    "serverInfo": {"name": NAME, "version": VERSION},
                }
            elif method == "health":
                # Keep this instant — Agent install/readiness probes time out if we
                # import rembg/onnx/opencv here (frozen cold-start was ~50s).
                result = {"status": "ready"}
            elif method == "invoke":
                params = req.get("params") or {}
                tool = params.get("tool") or params.get("name")
                args = params.get("arguments") or params.get("args") or {}
                result = invoke(str(tool), args)
            else:
                raise ValueError(f"unknown rpc: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "result": result}) + "\n")
        except Exception as e:  # noqa: BLE001
            sys.stdout.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req.get("id"),
                        "error": {"code": -32601, "message": str(e)},
                    }
                )
                + "\n"
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
