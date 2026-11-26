#!/usr/bin/env python3
"""Deadpan forecast writer for a city that does not exist.

Writes one forecast line to ``$MAKEFUN_OUTPUT_DIR/entry.txt``
(default ``/output/entry.txt``) for the make.fun bounty
"Deadpan Forecasts for Cities That Do Not Exist".

Before anything touches disk, the forecast is run through the
bounty gate: a single line of 1-160 printable characters, with no
hidden control, format, or separator characters. The write itself
is atomic by design. Bytes are first staged in a temporary file
inside the output directory -- never in /tmp, which lives on a
different filesystem than the grader's bind-mount and would make
os.replace fail with EXDEV. The staged file is fsynced, chmodded
to 0644, swapped into place with os.replace, and then verified by
reading it back and re-running the gate on what was actually
written.
"""

import os
import sys

FORECAST = ("In Glimmerwick, expect 4 cm of sideways rain, a high of 11, "
            "and fog thick enough to lose the mayor in. Umbrellas "
            "optional; dignity not guaranteed.")

MAX_CHARS = 160
ENTRY_NAME = "entry.txt"
STAGING_NAME = ".entry.txt.tmp"


# ---------------------------------------------------------------------------
# The gate: which characters may appear in a forecast line
# ---------------------------------------------------------------------------

def _is_control_code(code: int) -> bool:
    """True for C0 controls, DEL, and C1 controls."""
    return code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F


def _is_invisible_format(code: int) -> bool:
    """True for BOM, soft hyphen, and zero-width / invisible formatters."""
    return code in (
        0xFEFF, 0x00AD,
        0x200B, 0x200C, 0x200D, 0x2060, 0x2061, 0x2062, 0x2063,
        0x2064, 0xFFFC,
    )


def _is_separator_or_bidi(code: int) -> bool:
    """True for line/paragraph separators and bidi controls/isolates."""
    return (
        code in (0x2028, 0x2029)
        or 0x200E <= code <= 0x200F
        or 0x202A <= code <= 0x202E
        or 0x2066 <= code <= 0x2069
    )


def _is_surrogate(code: int) -> bool:
    """True for UTF-16 surrogate code points, which UTF-8 cannot hold."""
    return 0xD800 <= code <= 0xDFFF


def _reason_for_codepoint(code: int):
    """Short reason the code point is banned, or None when it is fine.

    The gate is strict on purpose: a forecast is one clean line of
    printable text, so anything that could hide, split, or re-order
    the line is refused.
    """
    if _is_control_code(code):
        return "control character"
    if _is_invisible_format(code):
        return "invisible format character"
    if _is_separator_or_bidi(code):
        return "separator or bidi control"
    if _is_surrogate(code):
        return "surrogate"
    return None


def _check_length_and_padding(text: str) -> None:
    """Refuse blank text, padded text, and text over the 160-char gate.

    Blank covers whitespace-only text. Leading or trailing padding
    is refused too: the gate counts characters, so padding must not
    silently eat the budget.
    """
    if text == "" or text.strip() == "":
        raise ValueError("forecast is empty or whitespace-only")
    if text != text.strip():
        raise ValueError("forecast has leading or trailing whitespace")
    if len(text) > MAX_CHARS:
        raise ValueError(
            "forecast is %d characters, over the %d-character limit"
            % (len(text), MAX_CHARS)
        )


def _check_no_newlines(text: str) -> None:
    """Refuse anything that would make the forecast more than one line."""
    if "\n" in text or "\r" in text:
        raise ValueError("forecast must be a single line")


def _check_no_forbidden_chars(text: str) -> None:
    """Refuse every forbidden character, naming its code point."""
    for ch in text:
        reason = _reason_for_codepoint(ord(ch))
        if reason is not None:
            raise ValueError(
                "forecast contains a forbidden character U+%04X (%s)"
                % (ord(ch), reason)
            )


def _check_utf8_roundtrip(text: str) -> None:
    """Encode to UTF-8 to prove the text is clean encodable text."""
    text.encode("utf-8")


def check_entry(text: str) -> None:
    """Raise ValueError if the text fails the gate; else return None."""
    if not isinstance(text, str):
        raise ValueError("forecast is not text")
    _check_length_and_padding(text)
    _check_no_newlines(text)
    _check_no_forbidden_chars(text)
    _check_utf8_roundtrip(text)


# ---------------------------------------------------------------------------
# Putting the forecast on disk
# ---------------------------------------------------------------------------

def find_output_dir() -> str:
    """Work out the output directory from the environment.

    Defaults to /output. A value that points at the entry file itself
    (ending in /entry.txt) is treated as its containing directory.
    """
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if out_dir.endswith("/" + ENTRY_NAME) or out_dir == ENTRY_NAME:
        out_dir = os.path.dirname(out_dir) or "."
    if not out_dir:
        out_dir = "/output"
    return os.path.normpath(out_dir)


def sweep_output_dir(out_dir: str) -> None:
    """Delete everything inside out_dir, never the directory itself.

    The grader mounts this directory, so deleting the mount point
    would fail. Stale files from an interrupted earlier run are swept
    here too.
    """
    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        if os.path.isdir(path) and not os.path.islink(path):
            for root, dirs, files in os.walk(path, topdown=False):
                for f in files:
                    os.unlink(os.path.join(root, f))
                for d in dirs:
                    os.rmdir(os.path.join(root, d))
            os.rmdir(path)
        else:
            os.unlink(path)


def _fsync_directory(out_dir: str) -> None:
    """Fsync the directory so a rename inside it is durable."""
    dir_fd = os.open(out_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _drop_stale_staging(tmp_path: str) -> None:
    """Remove a leftover staging file from a crashed earlier run."""
    try:
        os.unlink(tmp_path)
    except FileNotFoundError:
        pass


def _stage_bytes(tmp_path: str, data: bytes) -> None:
    """Write the bytes to the staging file and fsync them."""
    with open(tmp_path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp_path, 0o644)


def _swap_into_place(tmp_path: str, target: str) -> None:
    """Atomically move the staging file onto the entry path."""
    os.replace(tmp_path, target)
    os.chmod(target, 0o644)


def write_entry_atomically(out_dir: str, data: bytes) -> str:
    """Write data to entry.txt atomically and return its path."""
    target = os.path.join(out_dir, ENTRY_NAME)
    # Stage inside the output dir (same filesystem, so os.replace is
    # atomic). A stale staging file is discarded first so the create
    # below never inherits a half-written file.
    tmp_path = os.path.join(out_dir, STAGING_NAME)
    _drop_stale_staging(tmp_path)
    try:
        _stage_bytes(tmp_path, data)
        _swap_into_place(tmp_path, target)
        _fsync_directory(out_dir)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return target


def confirm_entry_on_disk(target: str, data: bytes) -> None:
    """Read entry.txt back: exact bytes, mode 0644, and the gate again."""
    with open(target, "rb") as fh:
        back = fh.read()
    if back != data:
        raise ValueError("read-back mismatch: entry.txt differs from input")
    if (os.stat(target).st_mode & 0o777) != 0o644:
        raise ValueError("entry.txt mode is not 0644")
    check_entry(back.decode("utf-8"))


def run() -> int:
    # FORECAST is the judged text: keep it byte-identical. Only the
    # surrounding plumbing (checks, staging, publication) may change.
    check_entry(FORECAST)
    data = FORECAST.encode("utf-8")

    out_dir = find_output_dir()
    os.makedirs(out_dir, exist_ok=True)
    sweep_output_dir(out_dir)
    target = write_entry_atomically(out_dir, data)
    confirm_entry_on_disk(target, data)

    print("wrote %s (%d characters)" % (target, len(FORECAST)))
    return 0


if __name__ == "__main__":
    sys.exit(run())
