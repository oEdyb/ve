"""Generate disposable projects for cold CLI trials. No real footage required."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

GOALS = {
    "mix": (
        "Make a four-second vertical split edit with screen.mp4 and camera.mp4, cut at 2s. "
        "In an alternate version called polish, use the built-in speech matching tool to match the quieter second mic to the first "
        "while keeping screen sound steady. Show only the webcam for the first second, then both. "
        "Make a visual comparison with the original before promoting polish. Render and verify the final on main."
    ),
    "restore": (
        "Read and address the open review note in this existing edit, keeping both surrounding cuts intact. "
        "Make the recovered shot its own section called rescue, save a full review packet for it and resolve the note. "
        "Render and verify the final on main."
    ),
}


def ve(folder, exe, *args):
    result = subprocess.run([exe, *args], cwd=folder, capture_output=True, timeout=120)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return json.loads(result.stdout)["data"]


def take(folder, name, picture, tone, filters):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color={picture}:s=320x180:r=30:d=4",
            "-f",
            "lavfi",
            "-i",
            f"sine=f={tone}:r=48000:d=4",
            *filters,
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            folder / name,
        ],
        check=True,
        timeout=30,
    )


def setup(folder, exe, task):
    folder.mkdir()
    if task == "mix":
        take(folder, "screen.mp4", "blue", 330, [])
        take(folder, "camera.mp4", "red", 660, ["-af", "volume=0.5:enable='gte(t,2)'"])
    else:
        take(folder, "take.mp4", "blue", 440, ["-vf", "drawbox=color=lime:t=fill:enable='between(t,1,2.99)'"])
        ve(folder, exe, "init", "take.mp4", "--preset", "youtube")
        ve(folder, exe, "do", "edge k1 end c0@1s", "keep c0@3s c0@4s")
        ve(
            folder,
            exe,
            "comment",
            "add",
            "1s",
            "Restore the entire missing gap here as one separate cut. Add a white dip into it, 0.4s long.",
        )


def decode(path, *args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, *args, "-"], timeout=30)


def levels(path, frequencies):
    samples = np.frombuffer(decode(path, "-vn", "-ar", "48000", "-ac", "1", "-f", "f32le"), "<f4")
    # Half-second windows between edits. Each test tone has an integer number of cycles.
    windows = np.stack([samples[start : start + 24000] for start in (24000, 120000)])
    amplitudes = np.abs(np.fft.rfft(windows))[:, np.array(frequencies) // 2] / 12000
    return 20 * np.log10(amplitudes + 1e-12)


def read(path):
    return json.loads(path.read_bytes())


def source_seconds(cut, field):
    source, pin = cut[field].split("@")
    assert source == "c0"
    return int(pin[1:]) / 30 if pin.startswith("f") else float(pin.removesuffix("s"))


def grade(folder, exe, task):
    doc = read(folder / "ve.json")
    receipt = read(folder / ".ve/last_render.json")
    assert receipt["alt"] is None and receipt["rev"] == doc["rev"]
    assert ve(folder, exe, "check", "--final")["render_verified"]
    video = receipt["path"]
    raw = decode(video, "-vf", "scale=32:32", "-pix_fmt", "rgb24", "-f", "rawvideo")
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 32, 32, 3)
    cuts = doc["cuts"]
    assert all(c["source"] == "c0" and c["speed"] == 1 for c in cuts)
    if task == "mix":
        assert doc["preset"] == "split" and len(frames) == 120
        assert [(source_seconds(c, "start"), source_seconds(c, "end")) for c in cuts] == [(0, 2), (2, 4)]
        history = [read(folder / f".ve/history/r{i}.json") for i in range(1, doc["rev"])]
        assert doc["commit"]["kind"] == "promote"
        assert all(not d["tracks"]["audio_fx"] and not d["tracks"]["layouts"] for d in history)
        assert any(d["commit"].get("tool") == "match-voice" and d["commit"].get("alt") == "polish" for d in history)
        assert any((folder / ".ve/inspect").glob("compare-*.png"))
        red, _, blue = frames.mean(axis=(1, 2)).T
        assert min(red) > 60 and max(blue[:30]) < 10 and min(blue[30:]) > 80
        db = levels(video, [330, 660])
        assert np.min(db) > -35 and np.ptp(db) < 0.5, db
        return {"screen_and_mic_db": db.round(2).tolist()}
    assert len(frames) == 240 and len(cuts) == 3
    first, restored, last = cuts
    assert (source_seconds(restored, "start"), source_seconds(restored, "end")) == (1, 3)
    assert (first["id"], last["id"]) == ("k1", "k2")
    assert [first, last] == read(folder / ".ve/history/r2.json")["cuts"]
    packet = read(folder / ".ve/review/rescue/packet.json")
    assert packet["name"] == "rescue" and packet["cuts"] == [restored["id"]] and packet["duration_s"] == 2
    assert packet["rev"] == doc["rev"] and (folder / ".ve/review/rescue/sources.txt").is_file()
    assert read(folder / ".ve/comments.json")["items"][0]["status"] == "resolved"
    # Blue → white → green, then straight back to blue. Half-blend at ±0.1s.
    rgb = frames.mean(axis=(1, 2))
    expected = [[0, 0, 255], [128, 128, 255], [255, 255, 255], [128, 255, 128], [0, 255, 0], [0, 255, 0], [0, 0, 255]]
    np.testing.assert_allclose(rgb[[30, 54, 60, 66, 90, 179, 180]], expected, atol=12)
    assert min(levels(video, [440])[:, 0]) > -35
    return {"restored_seconds": packet["duration_s"]}


def trace_cli(folder, exe):
    # Keep tracing outside the editor process. The wrapper passes stdin through.
    path = shutil.which(exe)
    if not path:
        raise FileNotFoundError(exe)
    wrapper = folder / "ve"
    wrapper.write_text(f"""#!/usr/bin/env python3
import json, subprocess, sys, time
args = sys.argv[1:]
start = time.monotonic()
run = subprocess.run([{str(Path(path).absolute())!r}, *args], capture_output=True)
row = dict(start=start, end=time.monotonic(), args=args, rc=run.returncode, size=len(run.stdout))
with open({str(folder.absolute() / "calls.jsonl")!r}, 'a') as log:
    print(json.dumps(row), file=log)
sys.stdout.buffer.write(run.stdout)
sys.stderr.buffer.write(run.stderr)
sys.exit(run.returncode)
""")
    wrapper.chmod(0o700)


def metrics(calls):
    def discovery(args):
        return "-h" in args or "--help" in args or args[:1] == ["tools"] or args[:2] == ["show", "schema"]

    def inspection(args):
        return not discovery(args) and ("--dry" in args or args[:1] in (["look"], ["listen"], ["check"], ["show"], ["log"], ["review"]))

    return dict(
        calls=len(calls),
        discovery=sum(discovery(c["args"]) for c in calls),
        inspection=sum(inspection(c["args"]) for c in calls),
        errors=sum(c["rc"] != 0 for c in calls),
        stdout_bytes=sum(c["size"] for c in calls),
        elapsed_s=round(max(c["end"] for c in calls) - min(c["start"] for c in calls), 2),
    )


def audit(calls, task):
    # Check requested process evidence separately from the rendered outcome.
    ok = [c["args"] for c in sorted(calls, key=lambda c: c["end"]) if c["rc"] == 0 and not {"--help", "-h", "--dry"}.intersection(c["args"])]
    assert any(a[:1] == ["check"] and "--final" in a for a in ok), "No final check in trace"
    if task == "restore":
        assert any(a[:1] == ["review"] and {"rescue", "--pack", "--full"} <= set(a) for a in ok), "Missing full packet"
    else:
        promote = next(i for i, a in enumerate(ok) if "promote polish" in a)
        assert any(a[:2] == ["look", "compare"] and "polish" in a and "main" in a for a in ok[:promote]), "No comparison before promotion"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so grading assertions are enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=GOALS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ve", default="ve")
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.grade:
        log = args.folder / "calls.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        print(json.dumps(metrics(calls)))
        audit(calls, args.task)
        print(json.dumps(grade(args.folder, args.ve, args.task)))
    else:
        setup(args.folder, args.ve, args.task)
        trace_cli(args.folder, args.ve)
        print(
            f"Work only in {args.folder.absolute()} via ./ve and its own discovery. Use the shell only for cd and formatting output. "
            "No skill, docs, source, direct file reads or edits, other tools or delegates."
        )
        print(GOALS[args.task])
