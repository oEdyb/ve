import re
from collections.abc import Iterator
from pathlib import Path

from .core.ops import options, text_content
from .core.schema import BackendUnavailable, Op, Refused
from .core.timeline import CompiledTimeline, Shot, span_fingerprint


def segments(t: CompiledTimeline, start: float, stop: float) -> Iterator[tuple[Shot, float, float, list[Op]]]:
    for shot in t.shots:
        a, b = max(start, shot.start_frame), min(stop, shot.end_frame)
        if a >= b:
            continue
        marks = sorted({a, b, *(f for op, lo, hi in t.pins if op.name in ("layout", "cam", "zoom") for f in (lo, hi) if a < f < b)})
        for left, right in zip(marks, marks[1:], strict=False):
            yield shot, left, right, [op for op, lo, hi in t.pins if lo <= left < hi]


def soundtrack(t: CompiledTimeline, start: float, stop: float, args: list[str | Path], filters: list[str], index: int) -> str:
    labels = ["[audio]"]
    for op, lo, hi in t.pins:
        if op.name not in ("music", "sfx") or hi <= start or lo >= stop:
            continue
        name = op.args[1]
        path = t.doc.assets[name].path if name in t.doc.assets else name
        offset = max(0, (start - lo) / t.fps)
        delay = round(max(0, (lo - start) / t.fps) * 48000)
        args.extend(["-ss", str(offset), "-t", str((min(hi, stop) - max(lo, start)) / t.fps), "-i", path])
        label = f"[effect{index}]"
        filters.append(f"[{index}:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS,adelay={delay}S:all=1{label}")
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
    label = "[video]"
    ordered = sorted(
        enumerate(t.pins),
        key=lambda item: (0 if options(item[1][0].args).get("depth") == "behind" else 1, item[0]),
    )
    for i, (op, lo, hi) in ordered:
        if op.name not in ("hook", "text", "place") or hi <= start or lo >= stop:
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
            name = op.args[1]
            path = Path(t.doc.assets[name].path if name in t.doc.assets else name)
            if path.suffix.lower() in (".html", ".htm"):
                raise BackendUnavailable("HTML playback requires a rasterized plate", "ve run html file=plate.html target=0s")
            offset = max(0, start - lo)
            timing = ""
            if path.suffix.lower() in (".mkv", ".webm", ".mov"):
                # Sample the plate on the program grid before trimming. Seeking
                # directly can drop the held frame between two slow plate ticks.
                args.extend(["-t", str((min(stop, hi) - lo) / t.fps + 1)])
                timing = f"fps={t.fps},trim=start_frame={round(offset)}:end_frame={round(min(stop, hi) - lo)},"
            elif path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                args.extend(["-ss", str(offset / t.fps)])
            args.extend(["-i", path])
            filters.append(
                f"[{index}:v]{timing}settb=AVTB,setpts=PTS-STARTPTS+{max(0, (lo - start) / t.fps)}/TB,format=rgba,scale={width}:-2[plate{i}]"
            )
            filters.append(f"{label}[plate{i}]overlay=0:(H-h)/2:{enable}{output}")
            index += 1
        if behind:
            matte, a = matte_for(t, opts.get("matte", ""), lo, hi)
            args.extend(["-ss", str(max(0, (start - a) / t.fps)), "-i", matte])
            filters.append(f"[{index}:v]setpts=PTS-STARTPTS+{max(0, (a - start) / t.fps)}/TB,scale={width}:{height},format=gray[alpha{i}]")
            index += 1
            filters.append(f"[fg{i}][alpha{i}]alphamerge[subj{i}]")
            filters.append(f"{output}[subj{i}]overlay={enable}[layer{i}]")
        label = f"[layer{i}]"
    return label, index
