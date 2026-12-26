"""Immutable review threads anchored to source time."""

import re
from itertools import chain
from typing import Literal, cast

import msgspec
from msgspec.structs import replace

from .ops import op_label
from .schema import Conflict, Refused, valid_agent
from .timeline import CompiledTimeline, WordTiming

Words = dict[str, list[WordTiming]]
ID = re.compile(r"n[1-9][0-9]*")


class CommentReply(msgspec.Struct, frozen=True):
    by: str
    text: str
    at: str


class Comment(msgspec.Struct, frozen=True, kw_only=True):
    id: str
    frame: int
    time_s: float
    x: float | None = None
    y: float | None = None
    text: str
    by: str
    alt: str | None = None
    rev: int = 1
    fp: str = ""
    created_at: str = ""
    cut_id: str | None = None
    source_anchor: str | None = None
    word_pin: str | None = None
    status: Literal["open", "resolved", "deleted"] = "open"
    previous_status: Literal["open", "resolved"] = "open"
    resolved_by: str | None = None
    resolved_at: str | None = None
    resolution: str = ""
    replies: tuple[CommentReply, ...] = ()
    version: int = 1


class CommentBook(msgspec.Struct, frozen=True):
    v: int = 1
    generation: int = 0
    next_id: int = 1
    items: tuple[Comment, ...] = ()


class MissingComment(Refused):
    pass


def _text(value: str) -> str:
    if not value.strip() or len(value.strip()) > 2000 or re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", value):
        raise Refused("Invalid comment text", "Use 1–2000 characters without controls except tabs and newlines")
    return value.strip()


def capture_anchor(timeline: CompiledTimeline, frame: int, words: Words) -> tuple[str | None, str | None, str | None]:
    for s in timeline.shots:
        if s.start_frame <= frame < s.end_frame:
            at = s.source_at(frame, timeline.fps)
            pin = next((f"{s.source}.{i}" for i, w in enumerate(words.get(s.source, [])) if w.start_s <= at < w.end_s), None)
            return s.id, f"{s.source}@{at:.9f}".rstrip("0").rstrip(".") + "s", pin
    return None, None, None


def position(comment: Comment, timeline: CompiledTimeline) -> tuple[int, float, str | None, bool]:
    if comment.source_anchor:
        src, _, stamp = comment.source_anchor.partition("@")
        at = float(stamp.removesuffix("s"))
        shots = timeline.shots
        original = timeline.shot_by_id.get(comment.cut_id) if comment.cut_id is not None else None
        # A trimmed cut can lose its anchor. Prefer every occurrence of its ID
        # before falling back to the first match in playback order.
        if original and len(timeline.shot_by_id) != len(shots):
            candidates = sorted(shots, key=lambda s: s.id != comment.cut_id)
        else:
            candidates = chain((original,), shots) if original else shots
        for shot in candidates:
            if shot.source == src and shot.start_s - 1e-9 <= at <= shot.end_s + 1e-9:
                f = shot.start_frame + round((at - shot.start_s) * timeline.fps / shot.speed)
                f = max(shot.start_frame, min(f, shot.end_frame - 1))
                return f, f / timeline.fps, shot.id, False
    return comment.frame, comment.time_s, None, comment.cut_id is not None


def project_comment(comment: Comment, timeline: CompiledTimeline | None, words: Words | None = None) -> dict[str, object]:
    data = cast(dict[str, object], msgspec.to_builtins(comment))
    active: list[dict[str, object]] = []
    now = None
    snippet = ""
    if timeline:
        f, seconds, cut, stale = position(comment, timeline)
        now = dict(frame=f, time_s=seconds, cut=cut, stale=stale)
        for op, a, b in timeline.pins:
            if a <= f < b:
                active.append(dict(id=op.id, op=op.name, label=op_label(op.args), **({"by": op.by} if op.by else {})))
    if words and comment.source_anchor:
        source, _, stamp = comment.source_anchor.partition("@")
        at = float(stamp.removesuffix("s"))
        rows = words.get(source, [])
        i = next((i for i, w in enumerate(rows) if w.end_s > at), len(rows))
        start = max(0, min(i - 3, len(rows) - 8))
        snippet = " ".join(w.text for w in rows[start : start + 8])[:500]
    data.update(now=now, active=active, words=snippet, look=f"ve look at {comment.id}" + (f" --alt {comment.alt}" if comment.alt else ""))
    return data


Change = tuple[CommentBook, Comment]


def add_comment(
    book: CommentBook,
    timeline: CompiledTimeline,
    words: Words,
    fp: str,
    frame: int,
    text: str,
    by: str,
    at: str,
    alt: str | None = None,
    x: float | None = None,
    y: float | None = None,
) -> Change:
    if not 0 <= frame < timeline.frames:
        raise Refused("Frame outside timeline", "ve show status")
    if (x is None) != (y is None) or any(v is not None and not 0 <= v <= 1 for v in (x, y)):
        raise Refused("Invalid coordinates", "Use --xy X,Y with both values in [0,1]")
    cut, anchor, pin = capture_anchor(timeline, frame, words)
    canvas = timeline.doc.canvas
    c = Comment(
        id=f"n{book.next_id}",
        frame=frame,
        time_s=frame * canvas.fps_den / canvas.fps_num,
        x=x,
        y=y,
        text=_text(text),
        by=valid_agent(by),
        alt=alt,
        rev=timeline.doc.rev,
        fp=fp,
        created_at=at,
        cut_id=cut,
        source_anchor=anchor,
        word_pin=pin,
    )
    return replace(book, generation=book.generation + 1, next_id=book.next_id + 1, items=(*book.items, c)), c


def find_comment(book: CommentBook, cid: str, expected_version: int | None = None, *, deleted: bool = False) -> Comment:
    if not ID.fullmatch(cid):
        raise Refused("Invalid comment ID", "ve show comments all")
    c = next((c for c in book.items if c.id == cid), None)
    if c is None or (c.status == "deleted" and not deleted):
        raise MissingComment("Comment not found", "ve show comments all")
    if expected_version is not None and expected_version != c.version:
        raise Conflict("Stale comment version", f"ve show comments {cid}")
    return c


def _update(book: CommentBook, c: Comment) -> Change:
    c = replace(c, version=c.version + 1)
    return replace(book, generation=book.generation + 1, items=tuple(c if item.id == c.id else item for item in book.items)), c


def _open(c: Comment) -> Comment:
    return replace(c, status="open", resolved_by=None, resolved_at=None, resolution="")


def reply_comment(book: CommentBook, cid: str, text: str, by: str, at: str, expected_version: int | None = None) -> Change:
    c = find_comment(book, cid, expected_version)
    reply = CommentReply(valid_agent(by), _text(text), at)
    return _update(book, replace(_open(c), replies=(*c.replies, reply)))


def resolve_comment(book: CommentBook, cid: str, by: str, at: str, resolution: str = "", expected_version: int | None = None) -> Change:
    c = find_comment(book, cid, expected_version)
    return _update(
        book, replace(c, status="resolved", resolved_by=valid_agent(by), resolved_at=at, resolution=_text(resolution) if resolution else "")
    )


def reopen_comment(book: CommentBook, cid: str, expected_version: int | None = None) -> Change:
    return _update(book, _open(find_comment(book, cid, expected_version, deleted=True)))


def delete_comment(book: CommentBook, cid: str, expected_version: int | None = None) -> Change:
    c = find_comment(book, cid, expected_version)
    return _update(book, replace(c, status="deleted", previous_status="resolved" if c.status == "resolved" else "open"))


def restore_comment(book: CommentBook, cid: str, expected_version: int | None = None) -> Change:
    c = find_comment(book, cid, expected_version, deleted=True)
    if c.status != "deleted":
        raise Refused("Comment is not deleted", f"ve show comments {cid}")
    return _update(book, replace(c, status=c.previous_status))
