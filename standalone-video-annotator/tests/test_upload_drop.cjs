"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");

const {
  computeAutomaticAlignment,
  extractDroppedFile,
  isFileDrag,
  mapSessionElapsedUsToAudioSeconds,
  mapSessionElapsedUsToMedia,
  normaliseParticipantMetadata,
  resolveCreateProjectTitle,
  setPlaybackButtonState,
  videoPlaybackState,
} = require(path.join(__dirname, "..", "app", "static", "app.js"));

const itemFile = { name: "training flight.mp4", size: 1024 };
const fileListFile = { name: "fallback.mov", size: 2048 };

assert.equal(
  extractDroppedFile({
    items: [
      { kind: "string", getAsFile: () => null },
      { kind: "file", getAsFile: () => itemFile },
    ],
    files: [fileListFile],
  }),
  itemFile,
  "DataTransfer.items should support Windows drag sources that do not populate files first",
);

assert.equal(
  extractDroppedFile({ items: [], files: [fileListFile] }),
  fileListFile,
  "DataTransfer.files remains the standard fallback",
);
assert.equal(extractDroppedFile({ items: [], files: [] }), null);

assert.equal(isFileDrag({ types: ["Files"], items: [], files: [] }), true);
assert.equal(
  isFileDrag({ types: [], items: [{ kind: "file" }], files: [] }),
  true,
);
assert.equal(isFileDrag({ types: ["text/plain"], items: [], files: [] }), false);
assert.equal(isFileDrag(null), false);

function fakeIcon(initiallyHidden) {
  const attributes = new Set(initiallyHidden ? ["hidden"] : []);
  return {
    hasAttribute: (name) => attributes.has(name),
    toggleAttribute(name, force) {
      if (force) attributes.add(name);
      else attributes.delete(name);
    },
  };
}

const playIcon = fakeIcon(false);
const pauseIcon = fakeIcon(true);
const buttonAttributes = {};
const playbackButton = {
  title: "",
  querySelector: (selector) => (selector === ".play-icon" ? playIcon : pauseIcon),
  setAttribute: (name, value) => {
    buttonAttributes[name] = value;
  },
};

setPlaybackButtonState(playbackButton, true);
assert.equal(playIcon.hasAttribute("hidden"), true);
assert.equal(pauseIcon.hasAttribute("hidden"), false);
assert.equal(buttonAttributes["aria-label"], "暂停");
assert.equal(buttonAttributes["aria-pressed"], "true");
assert.equal(playbackButton.title, "暂停");

setPlaybackButtonState(playbackButton, false);

const endpointAlignment = computeAutomaticAlignment({
  video: {
    start_request_elapsed_us: 2_000_000,
    stop_request_elapsed_us: 12_000_000,
  },
  session_start_elapsed_us: 0,
  session_end_elapsed_us: 15_000_000,
}, 20);
assert.equal(endpointAlignment.scale, 2);
assert.equal(endpointAlignment.offset_seconds, -4);
assert.equal(mapSessionElapsedUsToMedia(2_000_000, endpointAlignment), 0);
assert.equal(mapSessionElapsedUsToMedia(12_000_000, endpointAlignment), 20);

const fallbackAlignment = computeAutomaticAlignment({
  video: {
    start_request_elapsed_us: -1,
    stop_request_elapsed_us: -1,
  },
  session_start_elapsed_us: 0,
  session_end_elapsed_us: 10_000_000,
}, 10);
assert.equal(fallbackAlignment.scale, 1);
assert.equal(fallbackAlignment.offset_seconds, 0);

assert.equal(mapSessionElapsedUsToAudioSeconds(2_000_000, {
  sample_rate_hz: 100,
  anchors: [
    {sample_index: 0, elapsed_us: 1_000_000},
    {sample_index: 200, elapsed_us: 3_000_000},
  ],
}), 1);

assert.equal(
  resolveCreateProjectTitle(
    '  Instructor check  ',
    'session',
    {folderName: '20260901-001036-115'},
  ),
  'Instructor check',
);
assert.equal(
  resolveCreateProjectTitle('   ', 'session', {folderName: '20260901-001036-115'}),
  '20260901-001036-115',
);
assert.equal(
  resolveCreateProjectTitle('', 'video', {folderName: '20260901-001036-115'}),
  '',
);
assert.equal(resolveCreateProjectTitle('', 'session', null), '');
assert.equal(videoPlaybackState({
  project: {storage_mode: 'linked_session', video: {status: 'source_processing'}},
  source_session: {video: {processing: {status: 'pending'}}},
}).playable, false);
assert.equal(videoPlaybackState({
  project: {storage_mode: 'linked_session', video: {status: 'source_failed'}},
  source_session: {video: {processing: {
    status: 'failed', error: {code: 'black_video'},
  }}},
}).detail.includes('black_video'), true);
assert.equal(videoPlaybackState({
  project: {video: {status: 'ready'}},
}).playable, true);
assert.equal(videoPlaybackState({
  project: {video: {status: 'ready'}},
  source_session: {video: {processing: {status: 'pending'}}},
}).playable, true);
assert.deepEqual(
  normaliseParticipantMetadata({
    participant_id: " STU-001 ",
    training_stage: " Basic ",
    experience_level: null,
    instructor_id: " INS-003 ",
    crew_role: " PF ",
    ignored: "not exported",
  }),
  {
    participant_id: "STU-001",
    training_stage: "Basic",
    experience_level: "",
    instructor_id: "INS-003",
    crew_role: "PF",
  },
);
assert.equal(playIcon.hasAttribute("hidden"), false);
assert.equal(pauseIcon.hasAttribute("hidden"), true);
assert.equal(buttonAttributes["aria-label"], "播放");
assert.equal(buttonAttributes["aria-pressed"], "false");
assert.equal(playbackButton.title, "播放");

console.log("frontend interaction tests passed");
