"""`at.save("epoch7.pth", keep_last=3)`: keep only the newest numbered checkpoints on a run."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Pattern

from .errors import ValidationError

_LAST_NUMBER = re.compile(r"^(?P<prefix>.*?)(?P<number>\d+)(?P<suffix>\D*)$")


def series(name: str) -> Pattern[str]:
    """The names that belong with `name`: the same text around its last number. `epoch7.pth` -> `epoch<n>.pth`."""
    stem, extension = Path(name).stem, Path(name).suffix
    match = _LAST_NUMBER.match(stem)
    if match is None:
        raise ValidationError(f"keep_last needs a numbered file name such as 'epoch7.pth', not {name!r}")
    return re.compile(re.escape(match["prefix"]) + r"(\d+)" + re.escape(match["suffix"] + extension))


def prune(run: Any, name: str, keep_last: int) -> None:
    """Delete older files of the series of `name` from `run`, keeping `name` and the highest numbered others.
    A failure to delete is a warning: losing disk space is better than stopping a training job."""
    pattern = series(name)
    try:
        others = [(int(m[1]), found) for found in run.list_files() if found != name
                  for m in [pattern.fullmatch(found)] if m]
        for _, old in sorted(others, reverse=True)[keep_last - 1:]:
            run.delete_file(old)
    except Exception as e:
        logging.getLogger("authtracker").warning("Could not remove old files like %s (%s: %s)",
                                                 name, type(e).__name__, e)
