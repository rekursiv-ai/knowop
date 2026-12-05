#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Run a KnowOp tool worker on the socket it inherits from the host.
'''
# fmt: on

from __future__ import annotations

from knowop.connect.media_worker.worker import main


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
