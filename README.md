# `ve` — Agent-First Video Editor

`ve` is a CLI-native video editor built for AI coding agents and multi-agent swarms. Every project is a tiny JSON document (`ve.json`, typically 2–8 KB per revision) with deterministic frame-grid compilation, visual/audio inspection tools, reactive HTML/WebGL overlays, a live browser director stage (`ve play`), and DaVinci Resolve `.otio` export.

Only **3 Python runtime dependencies** (`msgspec`, `numpy`, `pillow`) plus `ffmpeg`/`ffprobe`.

## Highlights

- **Tiny JSON timelines, zero video duplication:** Every edit and `--alt` branch is a small JSON snapshot in `.ve/history/`. Source footage stays untouched in place.
- **Swarm-native concurrency:**
  - **Scoped writes (`--scope`):** Restrict agents to lanes (`visuals`, `audio`, `cuts`), program spans (`0s-30s`, `f0-f900`, `k1`), or named sections (`section:wayfarer`). Span and section scopes prevent downstream ripple.
  - **Optimistic conflict-free merge (`--rev N --merge`):** Parallel agents writing non-overlapping spans or separate track lanes merge atomically under `fcntl.flock`; overlapping writes or cut changes return structured `code: "CONFLICT"` errors.
  - **Branch variants (`version`, `--alt`, `merge`, `promote`):** Prototype hooks or beat slices in isolated branches, then `merge` disjoint track branches or `promote` a full cut variant onto `main`.
  - **Provenance & selective rollback (`--by <agent>`, `ve undo --by <agent>`):** Tag every edit with its author, inspect it in `ve show tracks` and `ve play` tooltips, or roll back one agent's track edits in a single atomic revision.
- **Audio & visual signals (`ve show map`):** Cached voice-energy RMS and 30-second used-span visual-motion tiles surface visual droughts, `emphasis_flat` moments, `visual_spikes`, and `silence_dips` without decoding unused footage.
- **Long-form inspection & partial previews:** Compact `ve show status` (add `--full` for full paths and hashes), kept-phrase search (`ve show words --search TEXT`), inclusive span previews (`ve render --proxy --span k10-k30`, reusing cached video chunks without touching the full render receipt), and process-group cleanup on timeout/SIGINT/SIGTERM/SIGHUP.
- **Audio craft (`air`, `mute`, `audio-fx`, `duck`):**
  - `air kN 0.35s [soft=12ms]` extends a cut's picture and system audio while swapping only the trailing voice tail for room tone from the same take (with equal-power crossfades and cut-owned tracking across trims, splits, moves, and drops).
  - `mute <span|cut> [soft=12ms] [track=microphone|system|all]` replaces unwanted speech/breaths with nearest quiet room tone from the same take (two-pass search with adaptive floor, seamless looping for long mutes, and digital-silence fallback on gated takes).
  - `audio-fx PIN gain=-5dB [track=microphone|system|all] [ramp=1.3s]` applies per-track gain with optional sample-accurate equal-power cosine ramps (`gain * cos(pi/2 * t / ramp)`).
  - `duck PIN [track=system|music|all] [depth=-10dB] [release=0.35s] [threshold=XdB]` lowers system audio under voice by default, falling back to music when there is no system audio. Use `track=all` for both. The default trigger is -35 dB for system and -45 dB for music to catch quieter speech. Set `threshold=` to override both.
- **Thought-aware join flow, webcam guards & audition reels (`ve show joins`, `ve listen join jN --variants`):** Every `ve do` cut, mute, or `audio-fx` edit returns an instant Flow Receipt showing words gained/lost, interrupted phrases or stray pickups (`BROKEN_THOUGHT`), retained words silenced by `mute` or extreme negative microphone `audio-fx` (`<= -24 dB`, respecting cosine `ramp=`, `MUTED_SPEECH`), nearby omitted continuations, and labeled repair ops. `CAM_DROPPED` flags sudden `screen`-only cuts when the webcam is otherwise live (suggesting the cut's prior/adjacent framing intact) and camera-expecting layouts whose camera track is missing or ended, with zero false positives on intentional `screen`-only videos. `ve listen join jN --variants` renders up to 3 editorial candidates into one level-matched A/B reel WAV without mutating `ve.json`. Edge-fingerprinted acceptances (`ve do "accept ..."`) survive earlier cut inserts and branch promotion while re-triggering if the join edge, gain, or layout changes. Opt-in cached acoustic checks (`ve show joins --analyze`, `ve check --audio`) surface sustained voice steps (`SOUND_JUMP`) without flagging isolated vocal emphasis.
- **Sections, Beat Ledger & Privacy-Enforced Review (`section`, `beat`, `index`, `ve review section`, `ve show digest`):** Anchor named sections to cut IDs with optional raw take windows and hard role allowlists (`raw=c5@1439s-1749s:camera,microphone` enforces privacy across paths, transcripts, indexes, and extracted frames). Pin editorial intent with `beat` (`BEAT_LOST`, `PAYOFF_WITHOUT_SETUP`), attach external source indexes (`ve do "index c4 events.json"`, `ve show index --unused`), and package compact section reviews (`ve review section <name> [--full] [--pack]`) or whole-video overviews (`ve show digest`).
- **Versioned Plugin Platform (`ve tools`, `ve run <name>`):** Drop-in Python plugins in `~/.config/ve/tools/` or `.ve/tools/` (`ToolSpec` with `api_version=1` and `kind`: `recipe | analyzer | check | generator`) receive lazy `ToolCtx.services` (`words`, `indexes`, `planned_audio`, `joins`, `sections`, `beats`, `cache_dir`). Includes offline `ve run analyze` (burned-in timecode frame extraction + JSON index import).
- **Reactive HTML/WebGL plates (`ve run html`), plate fades & native transitions (`place ... fade=`, `transition`):** Renders static or animated HTML/Canvas/WebGL overlays via headless Chrome CDP with `window.__veContext` and `window.__veSignal(t)` (`audio`, `motion`, `words`, `cuts`). Use `place ... fade=0.25s[,0.3s]` for smooth alpha fade-in/out on both still images and video plates (foreground or `depth=screen`, matching bit-for-bit across full and partial chunked renders), `place ... depth=screen` to place full-frame plates or trimmed video B-roll (`cue=`) beneath your active squircle webcam inset, or `depth=behind` for subject cutout compositing. Add frame-grid-preserving cut transitions with `transition <jN|kL:kR> dip [dur=0.4s] [color=black]` and `transition <kN> fade-in|fade-out [dur=0.4s] [color=black]` (YUV-native blending with zero drift on untouched frames, stable across cut inserts/skips, and fully chunk-cached). Cached alpha inspection (`CAM_COVERED`) warns only when an opaque foreground plate actually covers an active webcam inset.
- **Cutting Room Floor (`ve show unused`, `ve look source`, `ve listen joins`):** Inspect cut-away footage between joins (`ve show unused j8 [--search TEXT]`) with phrase splits, cached audio peaks, and copy-paste `keep ... after=kN|before=kN` restore ops. Scan 20+ minutes of raw footage in one annotated 6x8 contact sheet (`ve look source j8`), and audit cut edges by ear with single-pass per-join WAVs + 7s raw source continuations (`ve listen joins [jN]`).
- **Per-shot cached rendering (`ve render --proxy`, `ve render --final`):** Content-hashed per-shot video caching (moving cuts or editing audio reuses 100% of video chunks; changing 1 cut re-renders 1 shot; a long shot is cached in pieces of about 30 s of source, so a title or zoom in it re-renders only the pieces it touches) + single-pass 48 kHz audio master (with equal-power system-audio crossfades; the encoded track is cached too, so picture-only edits skip the mix) + low-priority `nice 19`.
- **Framing, music beds, and silence tightening:** Squircle webcam insets (`inset`, `inset-br/bl/tr/tl`, `camera` with `mirror=on|off` and `zoom=/fx=/fy=`), native `music`/`sfx` `cue=`/`fade=`/`gain=`/`to=kN`, `ve run music-bed` (LUFS-matched beds), pure `skip` op, and `ve run tighten` (adaptive silence edge snapping + pause squeezing).
- **Live director stage (`ve play`):** Zero-build browser UI with SSE live reload, content-keyed proxy cache (8-group LRU), click-to-pin frame comments (`note` lane + collapsible rail), side-by-side A/B Compare (`V` compare, `F` blink mode, `X` audio flip, synced playback), timeline ribbon, audio/motion sparkline, storyboard drawer, and branch/revision picker.
- **Pinned review comments (`ve show comments`, `ve comment`, `ve look at n1`):** Click any frame in `ve play` (or run `ve comment add`) to drop a spatial/temporal note in `.ve/comments.json` that follows the footage across trims without triggering re-renders or merge conflicts. `ve look at n1` renders the frame with a crosshair ring at the pin.
- **Revision log (`ve log`, `--msg`):** Attach optional `--msg` / `-m` notes on `ve do`, `ve run`, and `ve undo`, and inspect immutable chronological history with compact per-track diffs via `ve log [--by AGENT] [--alt NAME]`.
- **Technical verification (`ve check --final`):** Verifies frame-exact CFR output, resolution, frame rate, audio loudness (LUFS) and true peak (dBFS), missing source/overlay/audio assets (`MISSING_SOURCE`, `MISSING_ASSET`), near-cut overlay flash gaps (`PLATE_GAP`), and zero hard findings.
- **DaVinci Resolve handoff (`ve export otio`):** Exports clean OpenTimelineIO `.otio` timelines with speed ramps, J/L cuts, dialogue/system audio tracks, and markers.

## Requirements

- Python 3.11 (`uv` recommended)
- `ffmpeg` and `ffprobe` on `PATH`, and `fc-match` (fontconfig) for `text` and `hook`. Restart `ve play` after changing installed fonts or Fontconfig rules. The process caches font selection.
- Optional: `google-chrome-stable` (for `ve run html` plates), NVIDIA NVENC / Apple VideoToolbox (automatic GPU encoding), `ve-render` (optional GPU compositor, used for timelines with a `zoom`, `cam fullscreen`/`emphasis` or emoji in a text, or with `ve render --backend klippt`).

## Install

```bash
uv sync
uv run ve --help
```

Or install into your `PATH`:

```bash
uv tool install .
```

## Quickstart

```bash
# 1. Initialize a project from raw clips (or a Klippt handoff.json)
# Split pairs two files automatically (screen, webcam). Label tracks to group multiple takes.
# Webcam audio supplies voice and screen audio supplies system sound.
# Explicit mic= or dialogue= and system= replace the respective embedded streams.
ve init screen=screen.mp4 camera=cam.mp4 mic=voice.wav --preset split
# Alternatively, start with sequential clips.
ve init clip1.mp4 clip2.mp4 --preset short   # presets: short | split | youtube

# 2. Inspect pacing, droughts, and voice/motion beats
ve show map
ve show cuts
ve look storyboard
ve look compare main hook-a --at 0s,2s,5s

# 3. Edit declaratively (every command returns structured JSON)
ve do "edge k1 end c0@12.5s" "text 0s 'Ship faster' dur=2.5s" "zoom k1 1.15 ease=snappy" --msg "Tighten opening"

# 4. Watch live, pin frame comments, and A/B compare branches/revs in the browser
ve play
ve show comments
ve look at n1
ve log

# 5. Render and verify
ve render --final
ve check --final
ve export otio
```

## Multi-Agent Swarm Workflow

Multiple agents can safely edit the same project concurrently:

```bash
# Visual designer agent owns visuals on 0s–20s
ve do "hook 0s '24 hours -> 3 seconds' dur=3s" "zoom 4s 1.2 dur=4s" \
  --by opus --scope visuals,0s-20s --rev 4 --merge

# Audio/pacing agent concurrently owns audio across the whole timeline
ve do "sfx 3.2s whoosh.wav" "audio-fx k1 gain=1.5" \
  --by codex --scope audio --rev 4 --merge

# Or build isolated beat/hook branches and merge them cleanly
ve do "version hook-a" "version hook-b"
# Tools also accept --alt. Generated assets are shared, placements stay on that branch.
ve do "hook 0s 'Option A' dur=2.5s" --alt hook-a --by opus
ve do "sfx 0.2s hit.wav" --alt hook-b --by codex
ve do "merge hook-a hook-b"

# Roll back one agent's track edits without touching anyone else's work
ve undo --by opus
```

Edits land while `ve render` encodes. It renders the revision it started with and reports that `rev`. `ve check --final` rejects the file if the project has moved on. If a file it reads changes meanwhile, the render is refused and the previous output stays. Renders of one project run one at a time.

## Configuration

| Env var | Purpose |
|---|---|
| `VE_SFX_DIR` | Local sound-effects folder searched by `ve run sfx` (defaults to `~/dev/sfx-library`) |
| `VE_CUDA_LIBS` | Optional extra CUDA library path prepended to `LD_LIBRARY_PATH` when present |

## Architecture & Development

`vedit/v2/core/` is a strictly pure functional core (zero I/O, enforced via `import-linter`). All media I/O, locking, caching, rendering, and browser serving live in the outer layers.

```bash
uv run pytest
uv run pyright
uv run ruff check vedit tests
uv run lint-imports
```

## License

MIT — see [LICENSE](LICENSE).
