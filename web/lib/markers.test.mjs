import assert from "node:assert/strict";
import { test } from "node:test";

import { splitMarkers } from "./markers.mjs";

test("splits single [n] markers and keeps html as text", () => {
  assert.deepEqual(splitMarkers("a [1] b <script>x</script> [2]"), [
    { type: "text", value: "a " },
    { type: "cite", n: 1 },
    { type: "text", value: " b <script>x</script> " },
    { type: "cite", n: 2 },
  ]);
});

test("a list marker is not a citation", () => {
  assert.deepEqual(splitMarkers("[1, 2]"), [{ type: "text", value: "[1, 2]" }]);
});

test("adjacent markers and plain text", () => {
  assert.deepEqual(splitMarkers("x[1][2]"), [
    { type: "text", value: "x" },
    { type: "cite", n: 1 },
    { type: "cite", n: 2 },
  ]);
  assert.deepEqual(splitMarkers("no markers"), [{ type: "text", value: "no markers" }]);
  assert.deepEqual(splitMarkers(""), []);
});
