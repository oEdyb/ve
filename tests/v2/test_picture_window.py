from vedit.v2 import layers
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import ProjectDoc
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
