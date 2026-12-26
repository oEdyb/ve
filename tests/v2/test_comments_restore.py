import os
import signal

import pytest

from vedit.v2 import comments
from vedit.v2.core.schema import Refused
from vedit.v2.play import stage_state


@pytest.fixture(params=["fifo", "directory"])
def restored_path(project, request):
    path = project / ".ve/comments.json"
    os.mkfifo(path) if request.param == "fifo" else path.mkdir()

    def timeout(*_):
        pytest.fail("Blocked reading restored comments.json")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(5)
        yield path
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_stage_warns_about_unreadable_comments(project, restored_path):
    state = stage_state(project)
    assert state["comments_open"] is None
    assert any(f["code"] == "CORRUPT_COMMENTS" and f["sev"] == "advisory" for f in state["findings"])
    assert comments.book_generation(project) == 0


def test_comment_edit_refuses_non_file(project, restored_path):
    with pytest.raises(Refused) as exc:
        comments.mutate_reply(project, "n1", "reply", "reviewer")
    assert ".ve/comments.json" in exc.value.fix
    assert restored_path.is_fifo() or restored_path.is_dir()
