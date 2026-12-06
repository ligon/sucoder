"""Normalize CLI diagnostics for assertions across terminal settings."""

import re


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_BOX_DRAWING = re.compile(r"[\u2500-\u257f]")


def plain_output(result) -> str:
    """CLI output with styling, panel borders, and line wraps removed.

    typer renders ``BadParameter`` through a rich panel and forces terminal
    mode when ``GITHUB_ACTIONS`` (or ``FORCE_COLOR``) is set, so under CI the
    message is coloured and wrapped at 80 columns even though no terminal is
    attached.  A substring assertion on the raw output therefore depends on
    the console width; assert against this normalised text instead.
    """
    text = _ANSI_ESCAPE.sub("", result.output)
    text = _BOX_DRAWING.sub(" ", text)
    return " ".join(text.split())
