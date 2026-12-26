# Mixed editing regressions

Use synthetic takes with known pixels, timing and independent audio tones.
Give a fresh editor only the goal and the public CLI. Keep the fixtures, model
and prompts fixed across builds, with a new directory per attempt.

* Mix a split recording in an alternate version. Match a quiet microphone
  to the first cut without moving system levels. Compare before promotion.
* Recover a missing shot from a review note. Keep the neighboring edits,
  package the restored section for review and resolve the note.
* Verify the final revision, decoded picture and sound, and saved history.
  A faster wrong result fails. Report discovery, inspection and failed calls
  separately. Audit the session for outside edits or untraced calls.
* Keep the command, operation and built-in plugin inventory discoverable.
  Include a custom plugin beyond the first page without changing trust defaults.

For paired recordings, speech matching measures and adjusts voice alone.
Keep full-mix matching available with track=all. A half-amplitude second
mic needs 20 log10(2) = 6.02 dB. The screen needs 0 dB. The released tool
applied 2.04 dB to both, even though final verification succeeded.
Silent cuts are listed and skipped. Automatic gains use a separate layer so manual dips survive.
Preview microphone or system gain and mutes before ducking without writing
an edit or overwriting the other track's preview.

## Repeat a trial

Run from the checkout with its environment active. Use a new directory per
trial and substitute `restore` for `mix` to try the other goal.

```sh
trial=$(mktemp -d)/edit
python tests/v2/ax_mixed.py mix "$trial"
# Give the printed brief to a fresh editor. After it stops, run
python tests/v2/ax_mixed.py mix "$trial" --grade
```

The wrapper records calls in `calls.jsonl`. Elapsed time spans the first
through last CLI invocation. Errors can overlap any category. Inspection
includes dry runs, playback checks and review. Audit calls alongside the
session for skipped verification, workarounds and commands outside the
wrapper. A trace alone cannot detect those. Compare timings only for correct
outputs, and repeat before drawing conclusions about speed.

Run `pytest tests/v2/test_mixed_workflows.py tests/v2/test_tool_effects_lock_and_check.py`
for deterministic replays and discovery checks without a model.
