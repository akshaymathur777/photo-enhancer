# Reliclear — listing assets (App Review prep)

Local assets for Marketplace logo / screenshot upload. Logo can also be pushed via `anna-app apps sync-meta --logo …` (does not require a new cut for listing media alone).

## Positioning (Dec 14 rejection bar)

Reliclear is a **local photo editor** with optional AI accelerators — not an AI-enhance wrapper.

- Hero / About / screenshots must show **Edit / Looks / Effects / History / Download export** as the primary product. Original is preserved; Undo / Redo and reopen-restore are required editor UX.
- AI Enhance / Remove BG are secondary (“AI tools”).
- Zero-cost path: open image → edit locally → export with no Executa/AI call.

## Logo (preferred)

Teal full-bleed squircle + cream camera aperture + copper clarity spark. Brand colors match `bundle/styles.css` (`--accent` `#0F6E63`, cream `#F3EFE8`, copper `#9A3412`). No purple / neon glow.

| File | Use |
| --- | --- |
| `reliclear-logo-512.png` | **Preferred upload** — 512×512 PNG (Console / `sync-meta --logo`) |
| `reliclear-logo-1024.png` | Large square if Console asks for 1024 |
| `reliclear-logo-256.png` / `.webp` | Compact square (legacy Console size) |
| `reliclear-logo-{48,64,128}-preview.png` | Small-size readability checks (not for upload) |
| `reliclear-logo-ai-*.png` | Same aperture family / source variants |
| `harness-editor-first-ready.png` | **Preferred hero** — Edit selected first + AI tools last |
| `harness-edit-crop-export.png` | Edit crop success + Download / export (zero-cost path) |
| `harness-enhance-local-fallback.png` | Harness UI capture — Enhance local fallback |
| `harness-v01-ready.png` | Harness dashboard capture for Console screenshot |

Regenerate programmatic experiments with `python listing/render_logo.py` (optional; preferred mark is the aperture PNGs above).

## Screenshot checklist (local-editor-first)

Capture from live harness (`anna-app dev`) or installed draft, desktop viewport (~1280×720 or Console guidance):

1. **Hero / ready** — Reliclear brand + **Edit** selected first + Looks / Effects + optional AI tools + empty dropzone  
2. **Edit or Looks** — Crop/Adjust or a Looks preset with Before/After + Download / export visible  
3. **Optional AI** — Enhance or Remove BG success (local classical / rembg OK) — clearly secondary  
4. Do **not** claim Remove object / Upscale / Portrait (desktop-only; see `REMAINING.md`)

## Publish logo / meta

```bash
cd anna-photo-enhancer
anna-app apps sync-meta --logo listing/reliclear-logo-512.png
```

Or set `logo_file` in `app.json` (already `./listing/reliclear-logo-512.png`) and run `anna-app apps sync-meta`.

Manual Console path: [Anna Developer Console](https://anna.partners) → Apps → Reliclear (`reliclear`, id **726**) → Listing / Store / Media → upload logo PNG.
