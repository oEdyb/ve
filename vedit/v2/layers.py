import re
from pathlib import Path

from .core.audio import sample_at
from .core.ops import duration, fades, options, text_content
from .core.schema import BackendUnavailable, Op, Refused
from .core.timeline import CompiledTimeline, screen_plate, span_fingerprint
from .core.timeline import segments as segments
from .probe import seek_before


def _frames(t: CompiledTimeline, path: Path, first: int, last: int, rate: str, pad: str = "") -> tuple[int, str]:
    """Seek and filters that select canvas frames [first, last) of a video."""
    # ve run html and ve run cutout write these kinds and record their hash.
    sha = next((a.sha256 for a in t.doc.assets.values() if a.kind in ("plate_video", "alpha") and Path(a.path) == path), "")
    seek = seek_before(path, first / t.fps, last / t.fps, t.fps, sha)
    if not seek:
        return 0, f"fps={rate},{pad}trim=start_frame={first}:end_frame={last}"
    # Restore absolute timestamps, so fps rounds exactly as it does without a seek, on fractional rates too.
    return seek, f"setpts=PTS+round({seek}/TB),fps={rate},{pad}trim=start_pts={first}:end_pts={last}"


def plate_input(
    t: CompiledTimeline, op: Op, lo: int, hi: int, start: float, stop: float, width: int, rate: str
) -> tuple[Path, int, float, str]:
    name = op.args[1]
    path = Path(t.doc.assets[name].path if name in t.doc.assets else name)
    if path.suffix.lower() in (".html", ".htm"):
        raise BackendUnavailable("HTML playback requires a rasterized plate", "ve run html file=plate.html target=0s")
    cue = round(duration(options(op.args).get("cue", "0s"), zero=True) * t.fps)
    first = cue + round(max(0, start - lo))
    last = cue + round(min(stop, hi) - lo)
    seek, timing = 0, ""
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        seek, timing = _frames(t, path, first, last, rate, "tpad=stop_mode=clone:stop=-1,")
        timing += ","
    attack, release = fades(options(op.args))
    if (attack or release) and not timing:
        timing = f"loop=loop=-1:size=1:start=0,trim=end_frame={last - first},"
    timing += f"format=rgba,settb=expr=1/({rate}),"
    if attack or release:
        # A nonzero st prevents fade from treating the first decoded PTS as its origin.
        timing += f"setpts=N+{first - cue + 1},"
        if attack:
            timing += f"fade=t=in:st={1 / t.fps:.9f}:d={attack:.9f}:alpha=1,"
        if release:
            timing += f"fade=t=out:st={(hi - lo + 1) / t.fps - release:.9f}:d={release:.9f}:alpha=1,"
    return path, seek, last / t.fps + 1 - seek, f"{timing}setpts=N+{round(max(0, lo - start))},scale={width}:-2"


def soundtrack(t: CompiledTimeline, start: float, stop: float, args: list[str | Path], filters: list[str], index: int) -> str:
    c = t.doc.canvas
    first, last = (sample_at(f, c.fps_num, c.fps_den) for f in (start, stop))
    labels = ["[audio]"]
    for op, lo, hi in t.pins:
        if op.name not in ("music", "sfx") or hi <= start or lo >= stop:
            continue
        name = op.args[1]
        path = t.doc.assets[name].path if name in t.doc.assets else name
        opts = options(op.args)
        cue = float(opts.get("cue", "0s")[:-1])
        begin, end = (sample_at(f, c.fps_num, c.fps_den) for f in (lo, hi))
        elapsed = max(0, first - begin)
        delay = max(0, begin - first)
        length = min(last, end) - max(first, begin)
        total = end - begin
        args.extend(["-ss", str(cue + elapsed / 48000), "-t", str(length / 48000 + 0.05), "-i", path])
        label = f"[effect{index}]"
        gain = float(opts.get("gain", "0").removesuffix("dB"))
        chain = ["aresample=48000", "aformat=channel_layouts=stereo", f"atrim=end_sample={length}", f"volume={gain}dB"]
        # afade reads sample positions from PTS. Restore track time before fading.
        chain.append(f"asetpts=N+{elapsed}")
        attack, release = (round(x * 48000) for x in fades(opts))
        if attack:
            chain.append(f"afade=t=in:ss=0:ns={attack}")
        if release:
            chain.append(f"afade=t=out:ss={total - release}:ns={release}")
        chain.extend(["asetpts=N", f"adelay={delay}S:all=1"])
        filters.append(f"[{index}:a]" + ",".join(chain) + label)
        labels.append(label)
        index += 1
    if len(labels) == 1:
        return "[audio]"
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[mix]")
    return "[mix]"


def matte_for(t: CompiledTimeline, key: str, lo: int, hi: int) -> tuple[str, int]:
    fix = f"ve run cutout target=f{lo}-f{hi}"
    if key:
        item = t.doc.assets.get(key)
        if not item or item.kind != "alpha":
            raise Refused(f"Unknown cutout matte {key}", fix)
        span = re.fullmatch(r"(\d+)-(\d+)", item.span) if item.span else re.fullmatch(r"alpha-\d+-(\d+)-(\d+)", key)
        if not span or int(span[1]) > lo or hi > int(span[2]):
            raise Refused(f"Cutout matte {key} does not cover span", fix)
        a, b = int(span[1]), int(span[2])
        if item.fingerprint and item.fingerprint != span_fingerprint(t, a, b):
            raise Refused(f"Stale cutout matte {key}", fix)
        return item.path, a
    stale = False
    for name, item in reversed(list(t.doc.assets.items())):
        if item.kind != "alpha":
            continue
        span = re.fullmatch(r"(\d+)-(\d+)", item.span) if item.span else re.fullmatch(r"alpha-\d+-(\d+)-(\d+)", name)
        if span and int(span[1]) <= lo and hi <= int(span[2]):
            a, b = int(span[1]), int(span[2])
            if item.fingerprint and item.fingerprint != span_fingerprint(t, a, b):
                stale = True
                continue
            return item.path, a
    if stale:
        raise Refused("Stale cutout alpha for span", fix)
    raise Refused("No cutout alpha covering span", fix)


def picture(
    t: CompiledTimeline,
    start: float,
    stop: float,
    args: list[str | Path],
    filters: list[str],
    index: int,
    folder: Path,
    width: int,
    height: int,
) -> tuple[str, int]:
    rate = f"{t.doc.canvas.fps_num}/{t.doc.canvas.fps_den}"
    label = "[video]"
    ordered = sorted(
        enumerate(t.pins),
        key=lambda item: (0 if options(item[1][0].args).get("depth") == "behind" else 1, item[0]),
    )
    for i, (op, lo, hi) in ordered:
        if screen_plate(op) or op.name not in ("hook", "text", "place") or hi <= start or lo >= stop:
            continue
        enable = f"enable='between(n,{max(0, lo - start)},{hi - start - 1})'"
        opts = options(op.args)
        behind = opts.get("depth") == "behind"
        output = f"[mid{i}]" if behind else f"[layer{i}]"
        if behind:
            filters.append(f"{label}split[bg{i}][fg{i}]")
            label = f"[bg{i}]"
        if op.name in ("text", "hook"):
            path = folder / f"text{i}.txt"
            path.write_text(text_content(op))
            filters.append(
                f"{label}drawtext=textfile={path}:expansion=none:fontsize={width // 18}:fontcolor=white:borderw=2:x=(w-tw)/2:y=h*0.7:{enable}{output}"
            )
        else:
            path, seek, length, chain = plate_input(t, op, lo, hi, start, stop, width, rate)
            args.extend([*(["-ss", str(seek)] if seek else []), "-t", str(length), "-i", path])
            filters.append(f"[{index}:v]{chain}[plate{i}]")
            filters.append(f"{label}[plate{i}]overlay=0:(H-h)/2:{enable}{output}")
            index += 1
        if behind:
            matte, a = matte_for(t, opts.get("matte", ""), lo, hi)
            seek, chain = _frames(t, Path(matte), round(max(0, start - a)), round(min(stop, hi) - a), rate)
            args.extend([*(["-ss", str(seek)] if seek else []), "-i", matte])
            filters.append(
                f"[{index}:v]{chain},settb=expr=1/({rate}),setpts=N+{round(max(0, a - start))},scale={width}:{height},format=gray[alpha{i}]"
            )
            index += 1
            filters.append(f"[fg{i}][alpha{i}]alphamerge[subj{i}]")
            filters.append(f"{output}[subj{i}]overlay={enable}[layer{i}]")
        label = f"[layer{i}]"
    return label, index
