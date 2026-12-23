import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const appJs = readFileSync(join(root, "bundle", "app.js"), "utf8");
const indexHtml = readFileSync(join(root, "bundle", "index.html"), "utf8");
const canvasOps = readFileSync(join(root, "bundle", "canvas_ops.js"), "utf8");

test("bundle ships enhance, remove_bg, edit, looks, effects", () => {
  assert.match(appJs, /enhance:/);
  assert.match(appJs, /remove_bg:/);
  assert.match(appJs, /remove_object:/);
  assert.match(appJs, /crop:/);
  assert.match(appJs, /adjust:/);
  assert.match(appJs, /looks:/);
  assert.match(appJs, /SHIPPED_MODES\s*=\s*\[[\s\S]*"crop"[\s\S]*"enhance"[\s\S]*"remove_bg"/);
  assert.match(indexHtml, /data-cat="edit"/);
  assert.match(indexHtml, /data-cat="looks"/);
  assert.match(indexHtml, /data-cat="effects"/);
  assert.match(indexHtml, /data-cat="ai"/);
  assert.doesNotMatch(indexHtml, /data-cat="clean"/);
  assert.doesNotMatch(indexHtml, /data-mode="remove_object"/);
});

test("enhance prompt asks to preserve identity", () => {
  assert.match(appJs, /Keep the subject, composition, and identity unchanged/);
});

test("remove_bg prompt asks for transparent PNG", () => {
  assert.match(appJs, /transparent PNG/);
});

test("remove_object prompt helper retained for later unhide", () => {
  assert.match(appJs, /promptFor:\s*\(text\)\s*=>/);
  assert.match(appJs, /Remove the following from this photograph/);
});

test("upload uses image_input purpose", () => {
  assert.match(appJs, /purpose:\s*"image_input"/);
});

test("edit call uses image_url + prompt", () => {
  assert.match(appJs, /anna\.image\.edit\(\{[\s\S]*prompt[\s\S]*image_url/);
});

test("edit pins fal-ai/nano-banana-2 model", () => {
  assert.match(appJs, /EDIT_MODEL\s*=\s*"fal-ai\/nano-banana-2"/);
  assert.match(appJs, /anna\.image\.edit\(\{[\s\S]*model:\s*EDIT_MODEL/);
});

test("status maps 502 / APP_PROVIDER_ERROR to clear UX", () => {
  assert.match(appJs, /function formatHostError/);
  assert.match(appJs, /APP_PROVIDER_ERROR/);
  assert.match(appJs, /Photo editing on Anna is temporarily unavailable/);
  assert.match(appJs, /function isHostEditUnavailable/);
  assert.match(appJs, /APP_NOT_GRANTED/);
  assert.match(appJs, /Enable access for this app in Anna/);
});

test("enhance prefers declared local_enhance before optional host edit", () => {
  assert.match(appJs, /local_enhance/);
  assert.match(appJs, /fileToPngBase64/);
  assert.match(appJs, /invokeLocalTool/);
  assert.match(appJs, /function localToolCandidates/);
  assert.match(appJs, /bundled:photo-enhancer-local/);
  assert.match(appJs, /Done — enhanced\. You can download the result\./);
  const candidatesBlock = appJs.match(
    /function localToolCandidates\(\)[\s\S]*?^}/m
  )?.[0] || "";
  assert.match(candidatesBlock, /bundled:photo-enhancer-local/);
  assert.match(candidatesBlock, /tool-dev-photo-enhancer-local/);
  const bundledIdx = candidatesBlock.indexOf("bundled:photo-enhancer-local");
  const devIdx = candidatesBlock.indexOf("tool-dev-photo-enhancer-local");
  assert.ok(bundledIdx >= 0 && devIdx > bundledIdx, "tool-dev must be last resort");
});

test("remove_bg prefers local_remove_bg; canvas modes use browser ops", () => {
  assert.match(appJs, /local_remove_bg/);
  assert.match(appJs, /Done — background removed\. You can download the result\./);
  assert.match(appJs, /Repair Reliclear from Anna Agent/);
  assert.match(appJs, /LOCAL_TOOL_REPAIR_COPY/);
  assert.doesNotMatch(appJs, /uv pip install \"rembg\[cpu\]\"/);
  assert.match(appJs, /from \"\.\/canvas_ops\.js\"/);
  assert.match(appJs, /engine:\s*"canvas"/);
  assert.match(canvasOps, /export async function adjustImage/);
  assert.match(canvasOps, /export async function cropImage/);
  assert.match(canvasOps, /export async function applyLook/);
});

test("UI surfaces Edit/Looks/Effects discoverability chrome", () => {
  assert.match(indexHtml, /id="discover-hint"/);
  assert.match(indexHtml, /data-cat="edit"/);
  assert.match(indexHtml, /cat-sub/);
  assert.match(indexHtml, /id="cat-help"/);
  assert.match(indexHtml, /Edit on this device/);
  assert.match(indexHtml, /AI tools/);
  assert.match(appJs, /CATEGORY_HELP/);
  assert.match(appJs, /DISCOVER_STORAGE_KEY/);
  assert.match(appJs, /maybeShowDiscoverHint/);
  assert.match(appJs, /category\s*=\s*"edit"/);
});

test("Process button disabled while running", () => {
  assert.match(appJs, /runBtn\.disabled\s*=\s*true/);
  assert.match(appJs, /finally\s*\{[\s\S]*runBtn\.disabled/);
});

test("download affordance supports data URLs and host success copy", () => {
  assert.match(appJs, /function downloadResult/);
  assert.match(appJs, /a\.download\s*=/);
  assert.match(appJs, /You can download the result/);
  assert.match(appJs, /applied\. You can download the result/);
});

test("hero copy positions local editor first", () => {
  assert.match(indexHtml, /Photo editor/);
  assert.match(indexHtml, /AI tools are optional/);
  assert.match(indexHtml, /Download \/ export/);
  assert.doesNotMatch(indexHtml, /Zero-cost|executa|local polish/i);
  assert.doesNotMatch(appJs, /local polish|photo-enhancer-local installs|anna-app dev/);
});

test("UI accepts HEIC/HEIF and converts before process", () => {
  assert.match(indexHtml, /image\/heic/);
  assert.match(indexHtml, /\.heic/);
  assert.match(indexHtml, /JPG, PNG, WEBP, or HEIC/);
  assert.match(appJs, /function isAcceptedImageFile/);
  assert.match(appJs, /function isHeicFile/);
  assert.match(appJs, /function ensureProcessableImage/);
  assert.match(appJs, /function preloadHeic2Any/);
  assert.match(appJs, /HEIC_MAX_EDGE/);
  assert.match(appJs, /heic2any\.min\.js/);
  assert.match(appJs, /Please choose an image file \(JPG, PNG, WEBP, or HEIC\)\./);
  assert.match(appJs, /Converting this HEIC photo/);
});

test("process path caps size, caches HEIC/PNG, skips double encode", () => {
  assert.match(appJs, /PROCESS_MAX_EDGE\s*=\s*2048/);
  assert.match(appJs, /heicJpegCache/);
  assert.match(appJs, /pngB64Cache/);
  assert.match(appJs, /fitWithinMaxEdge\(bitmap\.width, bitmap\.height, PROCESS_MAX_EDGE\)/);
  assert.match(appJs, /ensureProcessableImage\(file\)/);
});

test("enhance mode help does not mention local polish outage copy", () => {
  assert.doesNotMatch(appJs, /local polish if Anna photo-edit is down/);
  assert.match(appJs, /Improve clarity, color, and detail\./);
});

test("editor preserves original and ships undo / history / persist chrome", () => {
  assert.match(indexHtml, /id="undo-btn"/);
  assert.match(indexHtml, /id="redo-btn"/);
  assert.match(indexHtml, /id="original-btn"/);
  assert.match(indexHtml, /id="reset-btn"/);
  assert.match(indexHtml, /id="history-list"/);
  assert.match(indexHtml, />Original</);
  assert.match(indexHtml, />Current</);
  assert.match(appJs, /from \"\.\/session_store\.js\"/);
  assert.match(appJs, /originalFile/);
  assert.match(appJs, /function commitEdit/);
  assert.match(appJs, /function undoEdit/);
  assert.match(appJs, /function redoEdit/);
  assert.match(appJs, /function restoreSessionIfAny/);
  assert.match(appJs, /Restored your last session/);
  assert.match(indexHtml, />Reset</);
  assert.match(indexHtml, />New photo</);
  assert.match(indexHtml, />Undo</);
  assert.match(indexHtml, />Redo</);
  const sessionStore = readFileSync(join(root, "bundle", "session_store.js"), "utf8");
  assert.match(sessionStore, /indexedDB\.open/);
  assert.match(sessionStore, /export async function saveSession/);
  assert.match(sessionStore, /export async function loadSession/);
  assert.match(sessionStore, /export async function clearSession/);
});

test("index loads anna-tool-ids before app module", () => {
  assert.match(indexHtml, /anna-tool-ids\.js/);
  const idsIdx = indexHtml.indexOf("anna-tool-ids.js");
  const appIdx = indexHtml.indexOf("app.js");
  assert.ok(idsIdx >= 0 && appIdx > idsIdx);
});
