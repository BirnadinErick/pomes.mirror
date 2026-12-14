import io
import sys


def ensure_utf8_stdio() -> None:
    """Force UTF-8 on stdio so Unicode table output renders on any console
    (e.g. Windows terminals whose default encoding is not UTF-8)."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            try:
                stream.reconfigure(encoding="utf-8")
            except ValueError, OSError:
                pass


def main() -> None:
    print("POMES Anlayzer: Polars based")
