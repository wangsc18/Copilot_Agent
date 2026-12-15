# Project Delivery Standard

All coding tasks in this repository default to:

`$stop-that-shit change -- <user request>`

Complete the explicit request, include only consequences required for that
request to work, and then stop.

## X-Plane Integration Boundary

- The requested agent must read state from and actually control X-Plane.
  Aircraft may change to match a suitable dataset or model; the simulator may not
  be replaced without the user's explicit agreement.
- Before downloading or deploying a controller, verify its actual simulator,
  aircraft, available weights and control interface. A JSBSim-only demonstration
  is not an X-Plane integration, even if both environments have the same aircraft.
- Do not ask the user to choose an aircraft before researching suitable models
  when the user has already allowed aircraft selection to follow the model.

## Approval Reuse

- Reuse existing approved command prefixes and stable tool entry points.
  Keep ordinary read/build/run commands simple; avoid changing shell wrappers
  that prevent previously approved rules from matching.
- Use apply_patch directly. If its sandbox helper fails, use the existing
  approved patch helper with plain-text stdin, not a new inline shell script
  containing the patch. Never use Base64 or long Text.Encoding commands.
- Do not claim persistent approval rules override sandbox failures or managed
  restrictions. Do not disable global protections merely to suppress prompts.

## Scope

Before starting work the user did not explicitly request, answer all four
questions:

1. Did the user request it?
2. Is it necessary for the requested behavior to work?
3. Is that need proven by reachable code, data, runtime behavior, or deployment
   conditions in the current task?
4. Would omitting it make the current delivery fail?

If every answer is not yes, do not implement it. Do not add refactors,
abstractions, dependencies, compatibility layers, safety mechanisms,
migrations, documentation, or subtasks because they may be useful later.

## Implementation

- Prioritize a usable result in the user's real scenario.
- Change only the requested code and indispensable direct callers.
- Do not fix unrelated issues or perform cosmetic refactors.
- Do not use subagents for small tasks. Parallelize only independent work that
  clearly shortens the current delivery.
- Report an unrelated risk only when it materially affects a current decision;
  do not implement it automatically.

## Verification

After implementation, perform only the smallest check that shows the requested
change basically works:

- Compile or syntax-check only the changed target.
- Cover the primary changed path with one focused test or minimal smoke test.
- When the user can validate directly in the real environment, deliver the
  runnable result and stop so the user can test it.
- Treat a real-scenario failure reported by the user as stronger evidence than
  an existing test result. Add only the check needed to reproduce that failure.
- Do not rerun a passing check merely for additional confidence.

The following require an explicit user request, or a necessity explanation and
user confirmation before execution:

- full regression suites or dozens of unrelated test cases;
- repeated builds, packaging, reviews, or audits;
- repository-wide scans, historical Session rechecks, or unrelated validation;
- extra performance, security, compatibility, or release checks;
- any verification expected to take more than five minutes.

## Completion

Stop when all four conditions hold:

1. The requested behavior is implemented.
2. Indispensable direct callers are updated.
3. One minimal focused check passed, or the result is ready for the user's
   real-scenario validation.
4. No known issue blocks use of the requested behavior.

The final delivery reports the result, the minimal verification, and real
blockers only. Do not add a final audit loop or process narrative for the sake
of appearing thorough.
