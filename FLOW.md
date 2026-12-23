# Join flow

The renderer and speech diagnostics use the same 48 kHz audio plan. Timeline
compilation uses supplied transcripts only. Join numbers follow picture cuts,
including seamless splits. Acceptances follow the two source edges or the mute
and its cut. Legacy acceptances remain unconditional.

Use `ve show joins` to review exceptions and `ve show joins j1` for one cut.
After an edit, the flow receipt shows affected words and repair operations.
`ve listen join j1 --variants` auditions feasible edits without saving them.
The WAV index contains the operations to pass to `ve do`.
