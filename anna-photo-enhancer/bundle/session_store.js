/**
 * Reliclear in-progress session persistence.
 * IndexedDB holds original + working + history blobs so leave/reopen restores work.
 * Anna host storage / localStorage keep a small pointer + fallback when IDB is unavailable.
 */

const DB_NAME = "reliclear-session";
const DB_VERSION = 1;
const STORE = "session";
const RECORD_KEY = "current";
const POINTER_KEY = "reliclear:session_pointer_v1";
const LS_FALLBACK_KEY = "reliclear:session_fallback_v1";
const MAX_HISTORY = 24;
const LS_MAX_CHARS = 4_200_000;

function openDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
  });
}

function idbReq(store, method, ...args) {
  return new Promise((resolve, reject) => {
    const req = store[method](...args);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error(`IndexedDB ${method} failed`));
  });
}

async function withStore(mode, fn) {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE, mode);
    const store = tx.objectStore(STORE);
    const result = await fn(store);
    await new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("IndexedDB transaction failed"));
      tx.onabort = () => reject(tx.error || new Error("IndexedDB transaction aborted"));
    });
    return result;
  } finally {
    db.close();
  }
}

export function blobToFile(blob, name, type) {
  const mime = type || blob?.type || "image/png";
  return new File([blob], name || "photo.png", {
    type: mime,
    lastModified: Date.now(),
  });
}

export async function fileToRecord(file) {
  if (!file) return null;
  const buf = await file.arrayBuffer();
  return {
    name: file.name || "photo.png",
    type: file.type || "image/png",
    blob: new Blob([buf], { type: file.type || "image/png" }),
  };
}

export async function recordToFile(rec) {
  if (!rec?.blob) return null;
  return blobToFile(rec.blob, rec.name, rec.type);
}

async function blobToDataUrl(blob) {
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return `data:${blob.type || "application/octet-stream"};base64,${btoa(binary)}`;
}

function dataUrlToBlob(dataUrl) {
  const raw = String(dataUrl || "");
  const comma = raw.indexOf(",");
  if (comma < 0) throw new Error("Invalid data URL");
  const header = raw.slice(0, comma);
  const mime = /data:([^;]+)/.exec(header)?.[1] || "image/png";
  const bin = atob(raw.slice(comma + 1));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

async function serializeForLocalStorage(snapshot) {
  const mapRec = async (rec) => {
    if (!rec?.blob) return rec;
    return {
      name: rec.name,
      type: rec.type,
      dataUrl: await blobToDataUrl(rec.blob),
    };
  };
  return {
    version: 1,
    savedAt: snapshot.savedAt,
    cursor: snapshot.cursor,
    original: await mapRec(snapshot.original),
    history: await Promise.all((snapshot.history || []).map(mapRec)),
  };
}

function deserializeFromLocalStorage(raw) {
  if (!raw || typeof raw !== "object") return null;
  const mapRec = (rec) => {
    if (!rec) return null;
    if (rec.blob) return rec;
    if (!rec.dataUrl) return null;
    return {
      name: rec.name,
      type: rec.type,
      blob: dataUrlToBlob(rec.dataUrl),
    };
  };
  return {
    version: 1,
    savedAt: raw.savedAt || Date.now(),
    cursor: Number(raw.cursor) || 0,
    original: mapRec(raw.original),
    history: (raw.history || []).map(mapRec).filter(Boolean),
  };
}

function writePointer(meta) {
  try {
    localStorage.setItem(POINTER_KEY, JSON.stringify(meta));
  } catch {
    /* quota / private mode */
  }
}

function clearPointer() {
  try {
    localStorage.removeItem(POINTER_KEY);
  } catch {
    /* ignore */
  }
}

export function clampHistory(history, cursor) {
  let steps = Array.isArray(history) ? history.slice() : [];
  let idx = Math.max(0, Math.min(Number(cursor) || 0, Math.max(0, steps.length - 1)));
  if (steps.length > MAX_HISTORY) {
    // Always keep Original (index 0) plus the newest edits.
    const original = steps[0];
    const tail = steps.slice(steps.length - (MAX_HISTORY - 1));
    steps = original ? [original, ...tail.filter((s) => s !== original)] : tail;
    idx = Math.min(idx, steps.length - 1);
  }
  return { history: steps, cursor: idx };
}

/**
 * @param {{ original: File, history: {id:string,label:string,file:File}[], cursor: number }} session
 */
export async function saveSession(session) {
  if (!session?.original || !Array.isArray(session.history) || !session.history.length) {
    await clearSession();
    return;
  }
  const clamped = clampHistory(session.history, session.cursor);
  const snapshot = {
    version: 1,
    savedAt: Date.now(),
    cursor: clamped.cursor,
    original: await fileToRecord(session.original),
    history: [],
  };
  for (const step of clamped.history) {
    snapshot.history.push({
      id: step.id,
      label: step.label,
      ...(await fileToRecord(step.file)),
    });
  }

  try {
    await withStore("readwrite", (store) => idbReq(store, "put", snapshot, RECORD_KEY));
    try {
      localStorage.removeItem(LS_FALLBACK_KEY);
    } catch {
      /* ignore */
    }
  } catch {
    try {
      const compact = await serializeForLocalStorage(snapshot);
      const json = JSON.stringify(compact);
      if (json.length <= LS_MAX_CHARS) {
        localStorage.setItem(LS_FALLBACK_KEY, json);
      }
    } catch {
      /* best-effort */
    }
  }

  writePointer({
    savedAt: snapshot.savedAt,
    fileName: snapshot.original?.name || "photo",
    steps: snapshot.history.length,
    cursor: snapshot.cursor,
  });
}

export async function loadSession() {
  try {
    const snap = await withStore("readonly", (store) => idbReq(store, "get", RECORD_KEY));
    if (snap?.original?.blob && Array.isArray(snap.history) && snap.history.length) {
      return snap;
    }
  } catch {
    /* fall through */
  }
  try {
    const raw = localStorage.getItem(LS_FALLBACK_KEY);
    if (raw) return deserializeFromLocalStorage(JSON.parse(raw));
  } catch {
    /* ignore */
  }
  return null;
}

export async function clearSession() {
  try {
    await withStore("readwrite", (store) => idbReq(store, "delete", RECORD_KEY));
  } catch {
    /* ignore */
  }
  try {
    localStorage.removeItem(LS_FALLBACK_KEY);
  } catch {
    /* ignore */
  }
  clearPointer();
}

export async function annaPointerGet(anna) {
  try {
    const stored = await anna?.storage?.get?.({ key: POINTER_KEY });
    return stored?.value || null;
  } catch {
    return null;
  }
}

export async function annaPointerSet(anna, value) {
  try {
    await anna?.storage?.set?.({ key: POINTER_KEY, value });
  } catch {
    /* host storage is best-effort */
  }
}

export async function annaPointerClear(anna) {
  try {
    await anna?.storage?.delete?.({ key: POINTER_KEY });
  } catch {
    try {
      await anna?.storage?.set?.({ key: POINTER_KEY, value: null });
    } catch {
      /* ignore */
    }
  }
}

export { MAX_HISTORY, POINTER_KEY };
