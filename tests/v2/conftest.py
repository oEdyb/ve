import json
import sys
import threading

import pytest

from vedit import media
from vedit.v2.cli import main
from vedit.v2.play import create_server


@pytest.fixture
def project(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    media.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
            "-c:v", "libx264", "-shortest", "a.mp4",
        ]
    )  # fmt: skip
    ve("init", "a.mp4", "--preset", "short")
    ve("do", "text 0s Hello dur=1s", "keep c0@1s c0@1.3s", "version alt")
    ve("do", "drop k2", "--alt", "alt")
    return tmp_path


@pytest.fixture
def server(project):
    srv = create_server(project, 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(5)
    assert not thread.is_alive()
