# Join flow

The renderer and speech diagnostics use the same 48 kHz audio plan. Timeline
compilation uses supplied transcripts only. Join numbers follow picture cuts,
including seamless splits. Acceptances follow the two source edges or the mute
and its cut. Legacy acceptances remain unconditional.

Use `ve show joins` to review exceptions and `ve show joins j1` for one cut.
After an edit, the flow receipt shows affected words and repair operations.
`ve listen join j1 --variants` auditions feasible edits without saving them.
The WAV index contains the operations to pass to `ve do`.

## Section review

Sections name timeline spans and optional raw take windows. A split preserves the
section's right edge. Review compares each raw window with the union of kept
source intervals. A role allowlist limits track references and event evidence in
review packets and digest. A beat survives when at least half its source range
survives, counting repeated footage once. Index manifests remain external.
Checks and read-only analyzers must leave the project revision unchanged.

```sh
ve do 'section opening k1-k3 promise="Explain the result" raw=c4@590s-600s:camera,microphone'
ve do 'beat c4@591s-c4@593s "Show the question" role=setup'
ve do 'index c4 events.json'
ve show index --unused --kind reaction
ve review section opening --full --pack
ve show digest
```

The packet contains JSON and a list of source paths. Because each path grants
access to a whole file, a restricted window hides excluded paths for the entire
take. Events are filtered by time. An event touching two windows must satisfy
both allowlists. Transcript lines use word midpoints and half-open intervals.
The example window excludes a word from 599.98s to 600.08s because its midpoint
is 600.03s.

A v1 manifest uses the take clock, including track offsets. Producers should
label every contributing role, including screen text used in a reaction.

```json
{
  "v": 1,
  "source_sha256": "...",
  "clock": "take_seconds",
  "producer": "analyze/1",
  "events": [
    {"start": 594, "end": 595, "kind": "reaction", "text": "laugh", "confidence": 0.9, "roles": ["camera"]}
  ]
}
```

### Screen plates, transitions, webcam checks, and review evidence

A screen plate replaces the screen under camera framing. Its `cue=` is on the
program frame grid, and `place ... fade=<in>[,<out>]` anchors alpha fades to the
plate's absolute span so partial and chunked renders match. Native cut
transitions (`transition <jN|kL:kR> dip` and `transition <kN> fade-in|fade-out`)
preserve the exact frame grid, blend in YUV without altering untouched frames,
and track cut splits cleanly. Foreground plates retain their ordering and warn
on covered insets (`CAM_COVERED`), while `CAM_DROPPED` flags sudden
`screen`-only cuts in webcam-led timelines or missing/ended camera tracks and
`MUTED_SPEECH` catches both `mute` ops and extreme negative microphone
`audio-fx` gains (`<= -24 dB`, respecting cosine ramps). Join acoustics are
opt-in, cached by effective source windows and audio edits. Offline source
indexing uses take seconds and limits frame access to allowed review spans.
