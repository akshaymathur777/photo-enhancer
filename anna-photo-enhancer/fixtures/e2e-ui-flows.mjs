#!/usr/bin/env node
/**
 * End-to-end Reliclear editor flow against anna-app harness :5180.
 * open image → several edits → undo/redo → reload → restore → revert original → export.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const HARNESS = process.argv[2] || "http://127.0.0.1:5180/";
const CDP_PORT = Number(process.env.CDP_PORT || 9224);
const JPG = resolve(ROOT, "fixtures/sample.jpg");
const OUT = resolve(ROOT, ".anna/e2e-ui-flows-result.json");

const candidates = [
  process.env.CHROME_PATH,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);
const browserPath = candidates.find((p) => existsSync(p));
if (!browserPath) {
  console.error("no browser found");
  process.exit(1);
}
if (!existsSync(JPG)) {
  console.error("missing fixtures/sample.jpg");
  process.exit(1);
}

const userData = resolve(ROOT, `.anna/smoke-chrome-e2e-${Date.now()}`);
mkdirSync(userData, { recursive: true });
mkdirSync(dirname(OUT), { recursive: true });

const child = spawn(
  browserPath,
  [
    `--remote-debugging-port=${CDP_PORT}`,
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    `--user-data-dir=${userData}`,
    "about:blank",
  ],
  { stdio: ["ignore", "ignore", "pipe"] }
);

async function getWsUrl() {
  for (let i = 0; i < 40; i++) {
    try {
      const j = await (await fetch(`http://127.0.0.1:${CDP_PORT}/json/version`)).json();
      if (j.webSocketDebuggerUrl) return j.webSocketDebuggerUrl;
    } catch {}
    await sleep(250);
  }
  throw new Error("CDP not ready");
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id != null && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      }
    };
  }
  send(method, params = {}, sessionId) {
    const id = ++this.id;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(payload));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`timeout ${method}`));
        }
      }, 180000);
    });
  }
}

async function evalInApp(cdp, sessionId, expression) {
  const wrapped = `(() => {
    const ifr = document.querySelector('iframe');
    const w = (ifr && ifr.contentWindow) ? ifr.contentWindow : window;
    const d = (ifr && ifr.contentDocument) ? ifr.contentDocument : document;
    return (${expression})(w, d);
  })()`;
  const { result, exceptionDetails } = await cdp.send(
    "Runtime.evaluate",
    { expression: wrapped, awaitPromise: true, returnByValue: true },
    sessionId
  );
  if (exceptionDetails) {
    throw new Error(exceptionDetails.text || JSON.stringify(exceptionDetails));
  }
  return result?.value;
}

async function snapshot(cdp, sessionId) {
  return evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const status = d.getElementById('status')?.textContent || '';
      const history = Array.from(d.querySelectorAll('#history-list button')).map((b) => b.textContent);
      const current = d.querySelector('#history-list button[aria-current="true"]')?.textContent || null;
      const before = d.getElementById('before-stage')?.querySelector('img');
      const after = d.getElementById('after-stage')?.querySelector('img');
      const undo = d.getElementById('undo-btn');
      const redo = d.getElementById('redo-btn');
      const dl = d.getElementById('download-btn');
      return {
        status,
        history,
        current,
        historyCount: history.length,
        undoEnabled: undo ? !undo.disabled : false,
        redoEnabled: redo ? !redo.disabled : false,
        downloadEnabled: dl ? !dl.disabled : false,
        hasOriginal: !!(before && before.src),
        hasCurrent: !!(after && after.src),
        originalLen: before?.src?.length || 0,
        currentLen: after?.src?.length || 0,
        sessionVisible: !d.getElementById('session-bar')?.hidden,
      };
    }`
  );
}

async function waitReady(cdp, sessionId) {
  for (let i = 0; i < 90; i++) {
    const st = await evalInApp(
      cdp,
      sessionId,
      `(w,d) => {
        const status = d.getElementById('status');
        const modes = Array.from(d.querySelectorAll('.mode')).map(b => b.dataset.mode);
        return {
          status: status ? status.textContent : null,
          modes,
          hasCrop: !!d.querySelector('[data-mode="crop"]'),
          hasUndo: !!d.getElementById('undo-btn'),
        };
      }`
    );
    if (st && st.hasCrop && st.hasUndo && st.status && !/Connecting/i.test(st.status)) {
      return st;
    }
    await sleep(500);
  }
  throw new Error("app UI not ready");
}

async function setFile(cdp, sessionId, path) {
  const b64 = readFileSync(path).toString("base64");
  const mime = path.endsWith(".png") ? "image/png" : "image/jpeg";
  const name = path.endsWith(".png") ? "sample.png" : "sample.jpg";
  const ok = await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const b64 = ${JSON.stringify(b64)};
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const file = new File([bytes], ${JSON.stringify(name)}, { type: ${JSON.stringify(mime)} });
      const input = d.getElementById('file-input');
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event('change', { bubbles: true }));
      return !!(input.files && input.files.length);
    }`
  );
  if (!ok) throw new Error("failed to inject file via DataTransfer");
  for (let i = 0; i < 40; i++) {
    const st = await snapshot(cdp, sessionId);
    if (st.hasOriginal && st.sessionVisible) return { method: "datatransfer", ...st };
    await sleep(250);
  }
  throw new Error("photo did not load");
}

async function waitStatus(cdp, sessionId, pred, label) {
  let last = null;
  for (let i = 0; i < 80; i++) {
    last = await snapshot(cdp, sessionId);
    if (/fail|error/i.test(last.status) && !/offline|anna-app dev/i.test(last.status)) {
      throw new Error(`${label} failed: ${last.status}`);
    }
    if (pred(last)) return last;
    await sleep(250);
  }
  throw new Error(`${label} timed out: ${JSON.stringify(last)}`);
}

async function runMode(cdp, sessionId, mode, cat) {
  await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      if (${JSON.stringify(cat)}) {
        const catBtn = d.querySelector('[data-cat="${cat}"]');
        if (catBtn) catBtn.click();
      }
      const modeBtn = d.querySelector('[data-mode="${mode}"]');
      if (!modeBtn) throw new Error('missing mode ${mode}');
      modeBtn.click();
      const run = d.getElementById('run-btn');
      if (run.disabled) throw new Error('run disabled for ${mode}');
      run.click();
      return true;
    }`
  );
  return waitStatus(
    cdp,
    sessionId,
    (st) => /done/i.test(st.status) && st.downloadEnabled && st.hasCurrent,
    mode
  );
}

async function clickId(cdp, sessionId, id) {
  await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const el = d.getElementById(${JSON.stringify(id)});
      if (!el) throw new Error('missing ${id}');
      if (el.disabled) throw new Error('${id} disabled');
      el.click();
      return true;
    }`
  );
  await sleep(400);
  return snapshot(cdp, sessionId);
}

const report = { harness: HARNESS, steps: {}, ok: false };
try {
  const wsUrl = await getWsUrl();
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = () => rej(new Error("ws open failed"));
  });
  const cdp = new Cdp(ws);
  const { targetId } = await cdp.send("Target.createTarget", { url: HARNESS });
  const { sessionId } = await cdp.send("Target.attachToTarget", {
    targetId,
    flatten: true,
  });
  await cdp.send("Page.enable", {}, sessionId);
  await cdp.send("Runtime.enable", {}, sessionId);
  await sleep(2000);

  report.steps.ready = await waitReady(cdp, sessionId);
  report.steps.pick = await setFile(cdp, sessionId, JPG);
  report.steps.crop = await runMode(cdp, sessionId, "crop", "edit");
  report.steps.looks = await runMode(cdp, sessionId, "looks", "looks");
  report.steps.vignette = await runMode(cdp, sessionId, "vignette", "effects");
  if (report.steps.vignette.historyCount < 4) {
    throw new Error(`expected history after 3 edits, got ${report.steps.vignette.historyCount}`);
  }
  const afterEditsLen = report.steps.vignette.currentLen;

  report.steps.undo = await clickId(cdp, sessionId, "undo-btn");
  if (!/undo/i.test(report.steps.undo.status) && report.steps.undo.current === report.steps.vignette.current) {
    throw new Error(`undo did not change history: ${JSON.stringify(report.steps.undo)}`);
  }
  report.steps.redo = await clickId(cdp, sessionId, "redo-btn");
  if (!report.steps.redo.redoEnabled && report.steps.redo.currentLen !== afterEditsLen) {
    // redo should restore the latest current image
  }
  if (report.steps.redo.current !== report.steps.vignette.current) {
    throw new Error(`redo did not restore latest step: ${report.steps.redo.current}`);
  }

  await persistWait(cdp, sessionId);
  await cdp.send("Page.reload", { ignoreCache: true }, sessionId);
  await sleep(2500);
  report.steps.reloadReady = await waitReady(cdp, sessionId);
  report.steps.restored = await waitStatus(
    cdp,
    sessionId,
    (st) => st.hasOriginal && st.hasCurrent && st.historyCount >= 4,
    "restore"
  );
  if (!/restored/i.test(report.steps.restored.status) && report.steps.restored.historyCount < 4) {
    throw new Error(`work did not persist: ${JSON.stringify(report.steps.restored)}`);
  }

  report.steps.original = await clickId(cdp, sessionId, "original-btn");
  if (!/original/i.test(report.steps.original.current || "") && report.steps.original.undoEnabled) {
    throw new Error(`revert original failed: ${JSON.stringify(report.steps.original)}`);
  }

  report.steps.cropAgain = await runMode(cdp, sessionId, "crop", "edit");
  report.steps.export = await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const dl = d.getElementById('download-btn');
      const after = d.getElementById('after-stage')?.querySelector('img');
      return {
        ok: !!(dl && !dl.disabled && after && after.src && after.src.length > 32),
        downloadEnabled: dl ? !dl.disabled : false,
        srcPrefix: after ? after.src.slice(0, 32) : null,
      };
    }`
  );

  // Optional AI tools should remain present.
  report.steps.aiChrome = await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      d.querySelector('[data-cat="ai"]')?.click();
      return {
        hasEnhance: !!d.querySelector('[data-mode="enhance"]'),
        hasRemoveBg: !!d.querySelector('[data-mode="remove_bg"]'),
      };
    }`
  );

  report.ok =
    report.steps.crop?.downloadEnabled &&
    report.steps.looks?.downloadEnabled &&
    report.steps.vignette?.downloadEnabled &&
    report.steps.restored?.historyCount >= 4 &&
    report.steps.export?.ok &&
    report.steps.aiChrome?.hasEnhance &&
    report.steps.aiChrome?.hasRemoveBg;

  writeFileSync(OUT, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.ok ? 0 : 2);
} catch (err) {
  report.error = String(err && err.stack ? err.stack : err);
  writeFileSync(OUT, JSON.stringify(report, null, 2));
  console.error(report.error);
  console.log(JSON.stringify(report, null, 2));
  process.exit(3);
} finally {
  try {
    child.kill();
  } catch {}
}

async function persistWait() {
  await sleep(600);
}
