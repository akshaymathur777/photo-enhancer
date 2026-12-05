# Reliclear — listing assets (App Review prep)

Local assets for Marketplace logo / screenshot upload. Logo can also be pushed via `anna-app apps sync-meta --logo …` (does not require a new cut for listing media alone).

## Logo (preferred)

Teal full-bleed squircle + cream camera aperture + copper clarity spark. Brand colors match `bundle/styles.css` (`--accent` `#0F6E63`, cream `#F3EFE8`, copper `#9A3412`). No purple / neon glow.

| File | Use |
| --- | --- |
| `reliclear-logo-512.png` | **Preferred upload** — 512×512 PNG (Console / `sync-meta --logo`) |
| `reliclear-logo-1024.png` | Large square if Console asks for 1024 |
| `reliclear-logo-256.png` / `.webp` | Compact square (legacy Console size) |
| `reliclear-logo-{48,64,128}-preview.png` | Small-size readability checks (not for upload) |
| `reliclear-logo-ai-*.png` | Same aperture family / source variants |
| `harness-enhance-local-fallback.png` | Harness UI capture — Enhance local fallback |
| `harness-v01-ready.png` | Harness dashboard capture for Console screenshot |

Regenerate programmatic experiments with `python listing/render_logo.py` (optional; preferred mark is the aperture PNGs above).

## Screenshot checklist (expanded editing cut)

Capture from live harness (`anna-app dev`) or installed draft, desktop viewport (~1280×720 or Console guidance):

1. **Hero / ready** — Reliclear brand + Clean/Edit/Looks/Effects categories + empty dropzone  
2. **Enhance or Remove BG success** — Before/After (local classical / rembg OK)  
3. **Edit or Looks** — Adjust/Crop or a Looks preset with Before/After  
4. Do **not** claim Remove object / Upscale / Portrait (desktop-only; see `REMAINING.md`)

## Publish logo / meta

```bash
cd anna-photo-enhancer
anna-app apps sync-meta --logo listing/reliclear-logo-512.png
```

Or set `logo_file` in `app.json` (already `./listing/reliclear-logo-512.png`) and run `anna-app apps sync-meta`.

Manual Console path: [Anna Developer Console](https://anna.partners) → Apps → Reliclear (`reliclear`, id **726**) → Listing / Store / Media → upload logo PNG.
