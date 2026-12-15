"use strict";

const assert = require("node:assert/strict");
const {
  computeAutomaticAlignment,
  mapSessionElapsedUsToMedia,
  mapSessionElapsedUsToAudioSeconds,
} = require("../app/static/app.js");

// Telemetry begins 30 minutes before the two-minute instructor video.
const alignment = computeAutomaticAlignment({
  video: {
    start_request_elapsed_us: 1_800_000_000,
    stop_request_elapsed_us: 1_920_000_000,
  },
  session_start_elapsed_us: 0,
  session_end_elapsed_us: 2_100_000_000,
}, 120);
assert.equal(alignment.scale, 1);
assert.equal(mapSessionElapsedUsToMedia(1_800_000_000, alignment), 0);
assert.equal(mapSessionElapsedUsToMedia(1_810_000_000, alignment), 10);
assert.equal(mapSessionElapsedUsToMedia(1_920_000_000, alignment), 120);
assert.equal(mapSessionElapsedUsToMedia(1_790_000_000, alignment), -10);
assert.equal(mapSessionElapsedUsToAudioSeconds(1_810_000_000, {
  sample_rate_hz: 100,
  anchors: [
    {sample_index: 0, elapsed_us: 0},
    {sample_index: 210_000, elapsed_us: 2_100_000_000},
  ],
}), 1810);
console.log("Delayed video: session events and audio offsets PASSED");
