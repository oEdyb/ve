from vedit.v2 import layers
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import AssetItem, ProjectDoc
from vedit.v2.core.timeline import CompiledTimeline


def test_picture_only_parses_visible_layers_and_keeps_original_indices(tmp_path, monkeypatch):
    earlier = parse_op("text f0 before dur=1s")
    visible = parse_op("text f30 now dur=1s")
    later = parse_op("text f60 after dur=1s")
    pins = ((earlier, 0, 30), (visible, 30, 60), (later, 60, 90), (visible, 30, 60))
    timeline = CompiledTimeline(ProjectDoc(), (), (), pins)
    original = layers.options

    def options(args):
        assert args == visible.args
        return original(args)

    monkeypatch.setattr(layers, "options", options)
    filters = []
    assert layers.picture(timeline, 30, 60, [], filters, 1, tmp_path, 640, 360) == ("[layer3]", 1)
    assert len(filters) == 2
    assert filters[0].startswith("[video]") and filters[0].endswith("[layer1]")
    assert filters[1].startswith("[layer1]") and filters[1].endswith("[layer3]")


def test_same_matte_file_with_different_start_frames_needs_two_inputs(tmp_path):
    assets = {
        "early": AssetItem("matte.mkv", "alpha", "", "0-30"),
        "late": AssetItem("matte.mkv", "alpha", "", "10-40"),
    }
    first = parse_op("text f0 First depth=behind matte=early to=f10")
    second = parse_op("text f10 Second depth=behind matte=late to=f20")
    timeline = CompiledTimeline(ProjectDoc(assets=assets), (), (), ((first, 0, 10), (second, 10, 20)))
    args = []
    layers.picture(timeline, 0, 20, args, [], 1, tmp_path, 640, 360)
    assert args == ["-i", "matte.mkv", "-i", "matte.mkv"]
