#!/usr/bin/env node
/**
 * End-to-end Reliclear UI flows against anna-app harness :5180.
 * Exercises: pick JPG → Enhance → Remove BG → Edit(crop) → download ready.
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
const PNG = resolve(ROOT, "fixtures/sample.png");
const OUT = resolve(ROOT, ".anna/e2e-ui-flows-result.json");

const candidates = [
  process.env.CHROME_PATH,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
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

const userData = resolve(ROOT, ".anna/smoke-chrome-e2e");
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
  // Prefer iframe content when harness wraps the SPA.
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

async function waitReady(cdp, sessionId) {
  for (let i = 0; i < 90; i++) {
    const st = await evalInApp(
      cdp,
      sessionId,
      `(w,d) => {
        const status = d.getElementById('status');
        const run = d.getElementById('run-btn');
        const modes = Array.from(d.querySelectorAll('.mode')).map(b => b.dataset.mode);
        return {
          status: status ? status.textContent : null,
          runDisabled: run ? run.disabled : null,
          modes,
          hasEnhance: !!d.querySelector('[data-mode="enhance"]'),
          hasRemoveBg: !!d.querySelector('[data-mode="remove_bg"]'),
        };
      }`
    );
    if (st && st.hasEnhance && st.hasRemoveBg && st.status && !/Connecting/i.test(st.status)) {
      return st;
    }
    await sleep(1000);
  }
  throw new Error("app UI not ready");
}

async function setFile(cdp, sessionId, path) {
  const node = await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const el = d.getElementById('file-input');
      if (!el) return null;
      // expose backend node id via CDP DOM
      el.setAttribute('data-e2e','1');
      return true;
    }`
  );
  if (!node) throw new Error("file-input missing");

  // Resolve nodeId in the right document (iframe if present).
  await cdp.send("DOM.enable", {}, sessionId);
  const { root } = await cdp.send("DOM.getDocument", { depth: -1 }, sessionId);
  async function findFileInput(nodeId) {
    const { nodeIds } = await cdp.send(
      "DOM.querySelectorAll",
      { nodeId, selector: "#file-input, iframe" },
      sessionId
    );
    for (const id of nodeIds || []) {
      const desc = await cdp.send("DOM.describeNode", { nodeId: id, depth: 0 }, sessionId);
      const name = desc?.node?.nodeName?.toLowerCase?.() || "";
      if (name === "input") return id;
      if (name === "iframe") {
        const { node: iframeNode } = await cdp.send(
          "DOM.describeNode",
          { nodeId: id, depth: 0, pierce: true },
          sessionId
        );
        // Fallback: query inside content document via Runtime + DOM.requestChildNodes is flaky;
        // use DOM.getDocument pierce then query again.
      }
    }
    // pierce full tree
    const { nodeIds: inputs } = await cdp.send(
      "DOM.querySelectorAll",
      { nodeId: root.nodeId, selector: "input#file-input" },
      sessionId
    );
    if (inputs?.length) return inputs[0];
    // Try iframe content document
    const { nodeIds: iframes } = await cdp.send(
      "DOM.querySelectorAll",
      { nodeId: root.nodeId, selector: "iframe" },
      sessionId
    );
    for (const ifr of iframes || []) {
      try {
        const { contentDocument } = await cdp.send(
          "DOM.describeNode",
          { nodeId: ifr },
          sessionId
        ).then(() => ({ contentDocument: null }));
      } catch {}
      // Use Page.getFrameTree + DOM.getDocument per frame
    }
    return null;
  }

  let inputId = await findFileInput(root.nodeId);
  if (!inputId) {
    // Frame-aware: list frames and attach
    const tree = await cdp.send("Page.getFrameTree", {}, sessionId);
    const frames = [];
    (function walk(f) {
      frames.push(f.frame);
      for (const c of f.childFrames || []) walk(c);
    })(tree.frameTree);
    for (const fr of frames) {
      try {
        const { root: frRoot } = await cdp.send(
          "DOM.getDocument",
          { depth: -1 },
          sessionId
        );
        const { nodeIds } = await cdp.send(
          "DOM.querySelectorAll",
          { nodeId: frRoot.nodeId, selector: "#file-input" },
          sessionId
        );
        if (nodeIds?.length) {
          inputId = nodeIds[0];
          break;
        }
      } catch {}
    }
  }
  if (!inputId) {
    // Last resort: create Object URL from base64 via page JS (bypass file input).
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
    return { method: "datatransfer" };
  }

  await cdp.send(
    "DOM.setFileInputFiles",
    { nodeId: inputId, files: [path] },
    sessionId
  );
  return { method: "cdp-files", nodeId: inputId };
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

  let last = null;
  for (let i = 0; i < 120; i++) {
    last = await evalInApp(
      cdp,
      sessionId,
      `(w,d) => {
        const status = d.getElementById('status')?.textContent || '';
        const dl = d.getElementById('download-btn');
        const after = d.getElementById('after-stage');
        const img = after ? after.querySelector('img') : null;
        return {
          status,
          downloadEnabled: dl ? !dl.disabled : false,
          hasAfterImg: !!(img && img.src),
          afterSrcLen: img && img.src ? img.src.length : 0,
          failed: /fail|error|✗/i.test(status),
          done: /done|download the result/i.test(status),
        };
      }`
    );
    if (last.failed) throw new Error(`${mode} failed: ${last.status}`);
    if (last.done && last.downloadEnabled && last.hasAfterImg) return last;
    await sleep(1000);
  }
  throw new Error(`${mode} timed out: ${JSON.stringify(last)}`);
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
  await sleep(3000);

  report.steps.ready = await waitReady(cdp, sessionId);
  report.steps.pickJpg = await setFile(cdp, sessionId, JPG);
  await sleep(1500);
  report.steps.enhance = await runMode(cdp, sessionId, "enhance", "clean");
  report.steps.remove_bg = await runMode(cdp, sessionId, "remove_bg", "clean");
  // re-pick in case rembg wiped; crop is canvas-only
  report.steps.repick = await setFile(cdp, sessionId, JPG);
  await sleep(1000);
  report.steps.crop = await runMode(cdp, sessionId, "crop", "edit");
  report.steps.downloadProbe = await evalInApp(
    cdp,
    sessionId,
    `(w,d) => {
      const dl = d.getElementById('download-btn');
      if (!dl || dl.disabled) return { ok: false, reason: 'download disabled' };
      // Do not navigate away; confirm click handler exists and result URL is present.
      const after = d.getElementById('after-stage')?.querySelector('img');
      return {
        ok: !!(after && after.src && after.src.length > 32),
        downloadEnabled: !dl.disabled,
        srcPrefix: after ? after.src.slice(0, 32) : null,
      };
    }`
  );

  report.ok =
    report.steps.enhance?.done &&
    report.steps.remove_bg?.done &&
    report.steps.crop?.done &&
    report.steps.downloadProbe?.ok;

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
