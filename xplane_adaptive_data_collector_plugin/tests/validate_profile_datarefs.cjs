"use strict";

const fs = require("fs");
const path = require("path");

function fail(message) {
  process.stderr.write("profile DataRef validation failed: " + message + "\n");
  process.exitCode = 1;
}

const dataRefsPath = process.argv[2];
const profilesDirectory = process.argv[3] || path.join(__dirname, "..", "profiles");
if (!dataRefsPath) {
  process.stderr.write(
    "Usage: node tests/validate_profile_datarefs.cjs <DataRefs.txt> [profiles-directory]\n"
  );
  process.exit(2);
}

const knownDataRefs = new Set(
  fs
    .readFileSync(dataRefsPath, "utf8")
    .split(/\r?\n/u)
    .map((line) => line.split("\t", 1)[0].trim())
    .filter((name) => name.startsWith("sim/"))
);

let checkedCandidates = 0;
for (const filename of fs.readdirSync(profilesDirectory).sort()) {
  if (path.extname(filename).toLowerCase() !== ".json") continue;
  const profile = JSON.parse(
    fs.readFileSync(path.join(profilesDirectory, filename), "utf8")
  );
  const channels = [
    ...(profile.controls || []).filter((channel) => channel.kind !== "command_phase"),
    ...(profile.states || []),
  ];
  for (const channel of channels) {
    for (const source of channel.sources || []) {
      checkedCandidates += 1;
      if (!knownDataRefs.has(source.path)) {
        fail(filename + ": " + channel.name + " references unknown DataRef " + source.path);
      }
    }
  }
}

if (!process.exitCode) {
  process.stdout.write(
    "profile DataRef validation passed: " + checkedCandidates + " candidates checked\n"
  );
}
