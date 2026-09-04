"""Protocol fixture for the Qwen3 C++ terminal frontend test."""

from __future__ import annotations

import sys


def read_frame() -> tuple[str, str] | None:
    header = sys.stdin.buffer.readline()
    if not header:
        return None
    frame_type, encoded_length = header.decode("ascii").rstrip("\n").split(" ")
    byte_count = int(encoded_length)
    payload = sys.stdin.buffer.read(byte_count)
    if sys.stdin.buffer.read(1) != b"\n":
        raise RuntimeError("missing frame terminator")
    return frame_type, payload.decode("utf-8")


def write_frame(frame_type: str, payload: str = "") -> None:
    encoded = payload.encode("utf-8")
    sys.stdout.buffer.write(f"{frame_type} {len(encoded)}\n".encode("ascii"))
    sys.stdout.buffer.write(encoded + b"\n")
    sys.stdout.buffer.flush()


def main() -> int:
    write_frame("READY", "fake")
    while True:
        frame = read_frame()
        if frame is None:
            return 0
        frame_type, payload = frame
        if frame_type == "QUIT":
            write_frame("BYE")
            return 0
        if frame_type == "CLEAR":
            write_frame("CLEARED")
            continue
        if frame_type == "CHAT":
            prefix = "回声："
            write_frame("TOKEN", prefix)
            response = prefix + payload
            write_frame("TOKEN", response)
            write_frame("DONE", response)
            continue
        write_frame("ERROR", "unexpected request")


if __name__ == "__main__":
    raise SystemExit(main())
