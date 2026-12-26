import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2.cache import Cache
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.otio import to_otio
from vedit.v2.core.schema import PRESETS, Refused, SourceTrack, format_pin, parse_pin, transition
from vedit.v2.core.timeline import WordTiming, compile_timeline


@pytest.mark.parametrize("value", ["c5.12", "c5.12<", "c5.12>", "c5.12-c5.18", "L4", "12.40s", "f372", "screen@94.67s"])
def test_pins(value):
    assert format_pin(parse_pin(value)) == value


def test_transitions():
    assert transition("empty", "ingest") == "ingested"
    assert transition("edited", "render") == "rendered"
    assert transition("rendered", "edit") == "edited"
    with pytest.raises(Refused):
        transition("empty", "render")
    for line in ["", "unknown", "keep", "edge k1 start", "text '"]:
        with pytest.raises(Refused):
            parse_op(line)


def test_compile():
    doc = replace(PRESETS["short"], state="ingested", sources={"c0": SourceTrack("c0", "screen", "test.mp4", duration_s=5, width=100)})
    ops = [parse_op(line) for line in ("keep c0.0-c0.1", "keep c0@2s c0@3s", "text c0.0 hello", "zoom L1 2", "audio-fx k2 gain=4")]
    doc, changes = apply_ops(doc, ops)
    assert len(changes) == 5 and doc.rev == 1
    assert apply_ops(doc, ops) == (doc, [])
    words = {"c0": [WordTiming(1, 1.1), WordTiming(1.2, 1.4)]}
    t = compile_timeline(doc, words)
    assert [(s.start_frame, s.end_frame) for s in t.shots] == [(0, 12), (12, 42)]
    assert [f.code for f in t.findings] == ["SHORT_SHOT"]
    otio = to_otio(t, t.findings)
    clip = otio["tracks"]["children"][0]["children"][0]
    assert clip["OTIO_SCHEMA"] == "Clip.2"
    assert clip["markers"][0]["metadata"]["Resolve_OTIO"] == {"Keywords": [], "Note": "Under 0.6s"}
    assert {f.code for f in compile_timeline(replace(doc, sources={}), {}).findings} == {"PIN_DRIFT", "MISSING_SOURCE", "EMPTY_TIMELINE"}
    assert not compile_timeline(apply_ops(doc, [parse_op("accept SHORT_SHOT k1")])[0], words).findings
    doc, _ = apply_ops(doc, [parse_op("move k2 0"), parse_op("edge k2 end c0@4s"), parse_op("remove t1")])
    assert not doc.tracks.texts and compile_timeline(doc, words).shots[0].end_frame == 60


def test_cache(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    src = tmp_path / "a"
    src.write_bytes(b"a")
    sha = cache.file_fingerprint(src)
    with monkeypatch.context() as patch:
        patch.setattr(media, "sha256", lambda _: pytest.fail("warm hash"))
        assert Cache(tmp_path).file_fingerprint(src) == sha
    src.write_bytes(b"b")
    assert cache.file_fingerprint(src) != sha
    for k in "abc":
        path = cache.root / k
        path.write_bytes(b"1")
        cache.register(k, "test", path, k == "a")
    assert cache.evict_lru(2) == ["b"]
    assert not (cache.root / "b").exists()
    assert cache.verify() == []
    (cache.root / "c").write_bytes(b"longer")
    assert cache.verify() == ["c"]


def project(*lines):
    doc = replace(
        PRESETS["short"], state="ingested", sources={"c0": SourceTrack("c0", "screen", "test.mp4", duration_s=40, width=100, fps_num=60)}
    )
    return apply_ops(doc, [parse_op(line) for line in lines])[0]


@pytest.mark.parametrize("line", ["keep 1s 2s", "keep f1 f30", "edge k1 start 1s", "edge k1 end f30"])
def test_source_clock(line):
    with pytest.raises(Refused, match="Source time requires a source prefix"):
        parse_op(line)


def test_duration_and_map():
    from vedit.v2.core.map import timeline_map

    doc = project(
        "keep c0@f60 c0@31s",
        "text 0s title",
        "hook 0s hi",
        "zoom f30 2 dur=2.5s",
        "cam 2s full to=f120",
        "place 3s-5s image.png",
        "music 0s song",
        "sfx 0s sound",
        "text c0.0 word",
    )
    t = compile_timeline(doc, {"c0": [WordTiming(1, 1.5)]})
    # The full-camera segment at frames 60–120 has only a screen source.
    assert [(f.code, f.at, f.sev) for f in t.findings] == [("CAM_DROPPED", "k1", "advisory")]
    assert {o.id: (a, b) for o, a, b in t.pins} == {
        "t1": (0, 60),
        "t2": (0, 75),
        "z1": (30, 105),
        "cam1": (60, 120),
        "ov1": (90, 150),
        "music1": (0, 60),
        "sfx1": (0, 60),
        "t3": (0, 15),
    }
    m = timeline_map(t)
    assert m["visual_droughts"] == [dict(from_s=5, to_s=30, duration_s=25)]
    assert m["cuts_per_min"] == 2 and len(m["windows"]) == 2
    assert m["windows"][0]["music"] == ["music1"]


def test_stable_ids():
    from vedit.v2.core.schema import VersionPatch

    doc = project("keep c0@0s c0@1s", "drop k1", "keep c0@1s c0@2s", "text 0s old", "remove t1", "text 0s new")
    assert doc.cuts[0].id == "k2" and doc.tracks.texts[0].id == "t2"
    doc = replace(doc, versions={"alt": VersionPatch((parse_op("keep c0@2s c0@3s"), parse_op("text 0s extra")))})
    doc = apply_ops(doc, [parse_op("keep c0@3s c0@4s"), parse_op("text 0s main")])[0]
    t = compile_timeline(doc, {}, "alt")
    assert [s.id for s in t.shots] == ["k2", "k3", "alt:k1"]
    assert [o.id for o, _, _ in t.pins] == ["t2", "t3", "alt:t1"]
    for line in ("drop k99", "edge k99 end c0@2s", "remove k2", "remove t99"):
        with pytest.raises(Refused) as exc:
            apply_ops(doc, [parse_op(line)])
        assert exc.value.fix == ("ve show tracks" if line.startswith("remove") else "ve show cuts")


def test_quantized_speed_and_html():
    doc = project("keep c0@0.013s c0@1.513s speed=1.5", "keep c0@2s c0@4s", "pace k2 lead=0.25", "place 0s plate.html")
    t = compile_timeline(doc, {})
    assert t.shots[0].start_s == 1 / 60 and t.shots[0].end_s == 91 / 60
    assert t.shots[0].audio_end_s == 0.75 and t.shots[1].audio_start_s == 0.75
    assert t.frames == 90 and t.findings[0].code == "HTML_UNRASTERIZED"
    assert to_otio(t)["tracks"]["children"][0]["children"][0]["effects"][0]["time_scalar"] == 1.5


def test_pinned_and_hash_retry(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    path = cache.root / "a"
    path.write_bytes(b"a")
    cache.register("a", "test", path, True)
    cache.register("a", "test", path)
    assert cache.evict_lru(0) == []
    sha = media.sha256

    def changed(p):
        digest = sha(p)
        if p.read_bytes() == b"a":
            p.write_bytes(b"changed")
        return digest

    monkeypatch.setattr(media, "sha256", changed)
    assert cache.file_fingerprint(path) == sha(path)


def test_bad_grid(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from vedit.v2.probe import Stream, grid

    monkeypatch.setattr(media, "run", lambda _: SimpleNamespace(stdout=b'{"packets":[{"pts_time":"0"}]}'))
    for stream in (Stream("video"), Stream("video", nb_frames="2", r_frame_rate="30/1")):
        with pytest.raises(Refused):
            grid(tmp_path, stream)


def test_jl_cut_trims_neighbor_and_single_otio_track():
    jdoc = project("keep c0@0s c0@1s", "keep c0@3s c0@4s lead=0.25")
    jt = compile_timeline(replace(jdoc, sources={"c0": replace(jdoc.sources["c0"], audio=True)}), {})
    assert not any(f.sev == "hard" for f in jt.findings)
    assert jt.shots[0].audio_end_s == pytest.approx(0.75)
    assert jt.shots[1].audio_start_s == pytest.approx(0.75)
    jtracks = to_otio(jt)["tracks"]["children"]
    assert [x["kind"] for x in jtracks] == ["Video", "Audio"]
    assert jtracks[-1]["children"][0]["source_range"]["duration"]["value"] == 22
    assert jtracks[-1]["children"][1]["source_range"]["start_time"]["value"] == 82

    ldoc = project("keep c0@0s c0@1s trail=0.25", "keep c0@3s c0@4s")
    lt = compile_timeline(replace(ldoc, sources={"c0": replace(ldoc.sources["c0"], audio=True)}), {})
    assert not any(f.sev == "hard" for f in lt.findings)
    assert lt.shots[0].audio_end_s == pytest.approx(1.25)
    assert lt.shots[1].audio_start_s == pytest.approx(1.25)


def test_jl_conflict_hard_finding():
    doc = project("keep c0@0s c0@1s trail=0.25", "keep c0@3s c0@4s lead=0.25")
    t = compile_timeline(replace(doc, sources={"c0": replace(doc.sources["c0"], audio=True)}), {})
    assert any(f.code == "JL_CONFLICT" and f.sev == "hard" for f in t.findings)


@pytest.mark.parametrize(("trail", "lead", "boundary"), [(0, 0.2, 24), (0.2, 0, 36)])
def test_otio_clean_dialogue_and_system_audio(trail, lead, boundary):
    doc = project(f"keep c0@0s c0@2s speed=2 trail={trail}", f"keep c0@4s c0@5s lead={lead}")
    sources = {
        "c0": replace(doc.sources["c0"], group="take"),
        "microphone": SourceTrack("microphone", "microphone", "raw.wav", duration_s=10, group="take", audio=True),
        "system": SourceTrack("system", "system", "system.wav", duration_s=10, group="take", audio=True),
        "dialogue": SourceTrack("dialogue", "dialogue", "/Tjörn/clean #1.wav", duration_s=10, audio=True),
    }
    cuts = tuple(replace(cut, dialogue_offset_s=0.0) for cut in doc.cuts)
    timeline = compile_timeline(replace(doc, sources=sources, cuts=cuts), {})
    tracks = to_otio(timeline)["tracks"]["children"]
    assert [track["name"] for track in tracks] == ["screen", "dialogue", "system"]
    for track in tracks[1:]:
        assert track["kind"] == "Audio"
        first, second = track["children"]
        assert first["source_range"]["duration"]["value"] == boundary
        assert second["source_range"]["duration"]["value"] == 60 - boundary
        (effect,) = first["effects"]
        assert effect["OTIO_SCHEMA"] == "LinearTimeWarp.1"
        assert effect["time_scalar"] == 2
    assert [track["children"][0]["media_references"]["DEFAULT_MEDIA"]["target_url"] for track in tracks] == [
        "test.mp4",
        "file:///Tj%C3%B6rn/clean%20%231.wav",
        "system.wav",
    ]


def test_map_counts_cut_starts_once_across_window_boundaries():
    from vedit.v2.core.map import timeline_map

    t = compile_timeline(project("keep c0@0s c0@15s", "keep c0@15s c0@29s", "keep c0@29s c0@31s"), {})
    scans = 0

    class Shots(tuple):
        def __iter__(self):
            nonlocal scans
            scans += 1
            return super().__iter__()

    mapped = timeline_map(replace(t, shots=Shots(t.shots)))
    assert [window["cuts"] for window in mapped["windows"]] == [1, 2, 0]
    assert scans <= 1
    assert [window["cuts"] for window in timeline_map(t, limit=1)["windows"]] == [1]


def test_transition_bounds_share_one_scan_and_preserve_document_joins():
    from vedit.v2.core.timeline import transition_bounds

    scans = 0

    class Rows(tuple):
        def __iter__(self):
            nonlocal scans
            scans += 1
            return super().__iter__()

    doc = project(*(f"keep c0@{i}s c0@{i + 1}s" for i in range(5)))
    doc = replace(doc, cuts=Rows((doc.cuts[0], replace(doc.cuts[1], source="missing"), *doc.cuts[2:])))
    t = compile_timeline(doc, {})
    t = replace(t, shots=Rows(t.shots))
    scans = 0
    for target in ("j3", "k3:k4"):
        assert transition_bounds(t, parse_op(f"transition {target} dip")) == (54, 60, 66)
    for target in ("j1", "k1:k3", "j5"):
        with pytest.raises(ValueError):
            transition_bounds(t, parse_op(f"transition {target} dip"))
    assert transition_bounds(t, parse_op("transition k5 fade-out")) == (108, 120, 120)
    assert scans <= 2


def test_map_bins_pins_once_in_document_order():
    from vedit.v2.core.map import timeline_map
    from vedit.v2.core.schema import Op

    class Pins(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    t = compile_timeline(project("keep c0@0s c0@31s"), {})
    edge = round(15 * t.fps)
    pins = Pins(
        [
            (Op("text", (), "later"), edge, edge * 2),
            (Op("cam", (), "across"), edge - 1, edge + 1),
            (Op("zoom", (), "early"), 0, edge),
            (Op("music", (), "bed"), 0, t.frames),
            (Op("hook", (), "outside"), t.frames, t.frames + 1),
            *((Op("text", (), str(i)), edge * 2, t.frames) for i in range(101)),
        ]
    )
    mapped = timeline_map(replace(t, pins=pins))
    assert [(w["visuals"], w["zooms"], w["music"]) for w in mapped["windows"]] == [
        (["across"], ["early"], ["bed"]),
        (["later", "across"], [], ["bed"]),
        ([str(i) for i in range(100)], [], ["bed"]),
    ]
    assert pins.scans == 1


@pytest.mark.parametrize("span,expanded", [
    ("c0@2s-4s", "c0@2s c0@4s"),
    ("take-1@f30-f60", "take-1@f30 take-1@f60"),
    ("c0@0.25s-f60", "c0@0.25s c0@f60"),
])
def test_keep_unused_source_range(span, expanded):
    assert parse_op(f"keep {span} after=k1") == parse_op(f"keep {expanded} after=k1")


@pytest.mark.parametrize("span", ["c0@2s-c1@4s", "2s-4s", "c0.2-4s", "c0@2s 4s"])
def test_keep_does_not_infer_a_clock_for_ambiguous_ranges(span):
    with pytest.raises(Refused):
        parse_op(f"keep {span}")


def test_leveling_preserves_manual_gains_in_batch_and_replay():
    from vedit.v2.core.ops import replay, versioned
    from vedit.v2.core.schema import VersionPatch

    cuts = [f"keep c0@{i}s c0@{i + 1}s" for i in range(4)]
    manual = [f"audio-fx k{i} gain=-12 track=microphone dur=0.25s" for i in range(1, 5)]
    doc = project(*cuts, *manual)
    gains = tuple(parse_op(f"audio-fx k{i} gain=3 track=microphone layer=match") for i in range(1, 5))

    branch = replace(doc, versions={"polish": VersionPatch(gains)})
    for current in (apply_ops(doc, gains)[0], versioned(branch, "polish"), replay(branch, "polish", doc, {})):
        assert current.tracks.audio_fx[:4] == doc.tracks.audio_fx
        assert [op.args for op in current.tracks.audio_fx[4:]] == [op.args for op in gains]
        again = apply_ops(current, gains)[0]
        assert len(again.tracks.audio_fx) == 8
