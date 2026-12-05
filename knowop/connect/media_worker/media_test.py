"""Test the local preview's file and size checks."""

from pathlib import Path

from sagent.tools.types import ToolContext, settled

import pytest

from knowop.connect.media_worker.media import Media


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "mime"),
    [("clip.mp4", "video/mp4"), ("voice.mp3", "audio/mpeg")],
)
async def test_media_returns_bounded_bytes(
    tmp_path: Path,
    name: str,
    mime: str,
) -> None:
    path = tmp_path / name
    path.write_bytes(b"clip")
    context = ToolContext(cwd=tmp_path)
    tool = Media(max_bytes=4)

    result = await settled(tool.call(context, {"file_path": name}))

    (attachment,) = result.attachments
    assert (attachment.mime_descriptor, attachment.data) == (mime, b"clip")
    assert tool.summary({"file_path": name}) == f"Media {name}"
    assert tool.serialize_key(context, {"file_path": name}) == str(path.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "kind", "reason"),
    [
        ("data.txt", "file", "not a video or audio file"),
        ("clip.mp4", "file", "preview limit"),
        ("clip.mp4", "directory", "not a regular file"),
        ("clip.mp4", "missing", "Could not read"),
    ],
)
async def test_media_refuses_other_files(
    tmp_path: Path,
    name: str,
    kind: str,
    reason: str,
) -> None:
    path = tmp_path / name
    if kind == "file":
        path.write_bytes(b"large")
    elif kind == "directory":
        path.mkdir()

    result = await settled(
        Media(max_bytes=4).call(ToolContext(cwd=tmp_path), {"file_path": name}),
    )

    assert not result.attachments
    assert reason in str(result.stderr)


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
