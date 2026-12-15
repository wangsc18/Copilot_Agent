# Channel Candidates

This directory contains offline evidence artifacts. It is intentionally outside
`profiles/`, which is the directory scanned by the runtime Profile loader.

Files here are not runtime Profiles:

- They use `channel_candidate_schema_version`, not `profile_schema_version`.
- Their status is `evidence_only`, never `approved`.
- They cannot be selected by the collector or promoted automatically.
- A duplicate or activity candidate is statistical evidence, not proof of
  equivalent flight semantics.

## Evidence workflow

1. Run the generic survey on every relevant aircraft and hardware combination.
2. Aggregate sessions with the same aircraft fingerprint and training subject:

   ```powershell
   python tools/aggregate_channel_evidence.py `
     "E:\sessions\session-a" `
     "E:\sessions\session-b" `
     --output "E:\evidence\channels.json"
   ```

3. Review resolution, validity, activity, ranges, and duplicate candidates with
   an instructor and the aircraft maintainer.
4. Validate candidate DataRefs against cockpit indications and control movement.
5. Create a new versioned file under `profiles/` only after manual review. Do not
   copy a candidate artifact into `profiles/` without converting it to the strict
   runtime Profile schema and completing the approval gates.

The aggregator maps every vector through the channel names and indexes recorded
in that session's `manifest.json`. A legacy 93-state session remains valid
evidence; channels introduced later are reported as absent for that session,
not as invalid samples.
