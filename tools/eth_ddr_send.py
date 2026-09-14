#!/usr/bin/env python3
"""Send a file to the NPU Ethernet-to-DDR AXI-stream DMA endpoint.

The Ethernet IP removes Ethernet/IP/UDP headers before presenting the UDP
payload to the RTL.  Each UDP payload is framed as:

    NPU1 | version:u8 | flags:u8 | header_len:u16 | dst_aref:u48 | len:u16
    <len bytes of file data>

All integer fields are little-endian.  A retry is safe because a retry writes
the same byte range to the same destination address.  UDP has no delivery
guarantee; use --repeat and --pace-ms when the board has no acknowledgement
channel, and verify the received image with the NPU/board-side checker.
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

MAGIC = b"NPU1"
VERSION = 1
HEADER_LEN = 16
MAX_PACKET_DATA = 0xFFFF
DEFAULT_CHUNK = 1400
DEFAULT_PORT = 8080  # 0x1f90, as used by README_ETH_DDR example


def make_packet(dst_aref: int, payload: bytes) -> bytes:
    if not 0 < len(payload) <= MAX_PACKET_DATA:
        raise ValueError("payload length must be in the range 1..65535")
    if not 0 <= dst_aref < (1 << 48):
        raise ValueError("destination AREF must fit in 48 bits")
    if dst_aref & 7:
        raise ValueError("destination AREF must be 8-byte aligned")
    header = struct.pack("<4sBBH", MAGIC, VERSION, 0, HEADER_LEN)
    header += dst_aref.to_bytes(6, "little")
    header += struct.pack("<H", len(payload))
    assert len(header) == HEADER_LEN
    return header + payload


def parse_int(value: str) -> int:
    return int(value, 0)


def send_file(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        raise FileNotFoundError(path)
    if args.chunk_size < 1 or args.chunk_size > MAX_PACKET_DATA:
        raise ValueError("--chunk-size must be in the range 1..65535")
    if args.chunk_size & 7:
        raise ValueError("--chunk-size must be a multiple of 8 so every packet destination is aligned")
    if args.repeat < 1:
        raise ValueError("--repeat must be positive")
    if args.pace_ms < 0:
        raise ValueError("--pace-ms must not be negative")

    data = path.read_bytes()
    if not data:
        raise ValueError("refusing to send an empty file")

    packets: list[tuple[int, bytes]] = []
    dst = args.dst_aref
    for offset in range(0, len(data), args.chunk_size):
        chunk = data[offset : offset + args.chunk_size]
        packets.append((dst, make_packet(dst, chunk)))
        dst += len(chunk)
    if dst > (1 << 48):
        raise ValueError("file range exceeds the 48-bit destination address")

    if args.dry_run:
        print(f"file={path} bytes={len(data)} packets={len(packets)}")
        for index, (address, packet) in enumerate(packets):
            print(f"packet={index} dst_aref=0x{address:012x} bytes={len(packet)-HEADER_LEN} "
                  f"wire_bytes={len(packet)} header={packet[:HEADER_LEN].hex()}")
        return 0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        destination = (args.fpga_ip, args.port)
        for index, (address, packet) in enumerate(packets):
            for attempt in range(args.repeat):
                sock.sendto(packet, destination)
                if args.pace_ms:
                    time.sleep(args.pace_ms / 1000.0)
                if attempt + 1 < args.repeat:
                    print(f"retry packet={index} dst_aref=0x{address:x} "
                          f"attempt={attempt + 2}/{args.repeat}", file=sys.stderr)
            print(f"sent packet={index + 1}/{len(packets)} dst_aref=0x{address:012x} "
                  f"bytes={len(packet)-HEADER_LEN}", file=sys.stderr)
    finally:
        sock.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="file to write into DDR")
    parser.add_argument("--dst-aref", required=True, type=parse_int,
                        help="48-bit 8-byte-aligned physical DDR destination")
    parser.add_argument("--fpga-ip", default="192.168.0.2",
                        help="FPGA IPv4 address (default: 192.168.0.2)")
    parser.add_argument("--port", default=DEFAULT_PORT, type=int,
                        help=f"UDP destination port (default: {DEFAULT_PORT})")
    parser.add_argument("--chunk-size", default=DEFAULT_CHUNK, type=int,
                        help=f"bytes per UDP payload (default: {DEFAULT_CHUNK})")
    parser.add_argument("--repeat", default=1, type=int,
                        help="send each packet this many times (default: 1)")
    parser.add_argument("--pace-ms", default=0.0, type=float,
                        help="delay after each send, including retries")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print packet layout without networking")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return send_file(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
