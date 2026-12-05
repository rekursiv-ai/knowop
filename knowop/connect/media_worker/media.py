"""Read bounded audio and video attachments for the KnowOp explorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated

import asyncio
import mimetypes
import os
import stat

from sagent.journal.types import Attachment, ReadResult
from sagent.tools.display import ToolDisplay
from sagent.tools.types import (
    ToolOutput,
    ToolStreamingResult,
    json_schema,
    parse,
    whole_output,
)


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from sagent.tools.types import ToolContext
    from treekle import PlainTree


__all__ = ["Media"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Media:
    """Read the bytes of a local audio or video preview."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Arguments:
        """The file to play."""

        file_path: Annotated[str, "Absolute path to the media file."]

    name = "Media"
    description = "Read audio or video bytes for the KnowOp explorer."
    schema = json_schema(Arguments)
    display: ToolDisplay = field(default=ToolDisplay())
    max_bytes: int = 50 << 20

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        """Return the name of the file."""
        return f"Media {arguments.get('file_path', '')}"

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str:
        """Use the same file serialization key as Read."""
        return str(context.path(parse(arguments, Media.Arguments).file_path).resolve())

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[ReadResult, Attachment | str, str]:
        """Return the media as an attachment, or a refusal."""
        path = context.path(parse(arguments, Media.Arguments).file_path)
        return whole_output(asyncio.to_thread(self._read, path))

    def _read(self, path: Path) -> ToolOutput[ReadResult, Attachment | str, str]:
        mime, _ = mimetypes.guess_type(path)
        if mime is None or not mime.startswith(("audio/", "video/")):
            return _refused(f"{path} is not a video or audio file.")
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    return _refused(f"{path} is not a regular file.")
                with os.fdopen(fd, "rb", closefd=False) as file:
                    data = file.read(self.max_bytes + 1)
            finally:
                os.close(fd)
        except OSError as error:
            return _refused(f"Could not read {path}: {error}")
        if len(data) > self.max_bytes:
            return _refused(
                f"{path} exceeds the {self.max_bytes:,}-byte preview limit.",
            )
        return ToolOutput(
            stdout=(f"[media: {path}]", Attachment(mime_descriptor=mime, data=data)),
            result=ReadResult(path=str(path)),
        )


def _refused(reason: str) -> ToolOutput[ReadResult, Attachment | str, str]:
    return ToolOutput(stderr=(reason,), result=ReadResult(exit_code=1))
