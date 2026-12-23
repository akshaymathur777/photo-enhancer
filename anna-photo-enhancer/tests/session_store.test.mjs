import assert from "node:assert/strict";
import test from "node:test";
import { MAX_HISTORY, clampHistory } from "../bundle/session_store.js";

test("clampHistory keeps original and newest edits", () => {
  const history = Array.from({ length: MAX_HISTORY + 5 }, (_, i) => ({
    id: `s${i}`,
    label: i === 0 ? "Original" : `Edit ${i}`,
  }));
  const out = clampHistory(history, history.length - 1);
  assert.equal(out.history.length, MAX_HISTORY);
  assert.equal(out.history[0].label, "Original");
  assert.equal(out.history.at(-1).label, `Edit ${MAX_HISTORY + 4}`);
  assert.equal(out.cursor, MAX_HISTORY - 1);
});

test("clampHistory bounds cursor", () => {
  const history = [{ id: "a", label: "Original" }, { id: "b", label: "Crop" }];
  assert.equal(clampHistory(history, 9).cursor, 1);
  assert.equal(clampHistory(history, -2).cursor, 0);
});
