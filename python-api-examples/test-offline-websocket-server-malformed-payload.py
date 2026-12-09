#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation

"""
Regression test for the binary message handling of
sherpa-onnx-offline-websocket-server, which sizes its audio buffer from
the byte count announced in the first 8 bytes of the first binary
message. Messages that announce one size and deliver another, and headers
with an invalid sample rate or byte size, must close the connection, and
valid requests must still be decoded.

Start the server first, install websockets, then run

  python3 python-api-examples/test-offline-websocket-server-malformed-payload.py
"""

import argparse
import asyncio
import json
import struct

import websockets

RECV_TIMEOUT = 10.0  # seconds
SAMPLE_RATE = 16000
VALID_BYTE_SIZE = SAMPLE_RATE * 4  # one second of float32 silence
TOO_LARGE_BYTE_SIZE = 2000000000  # far above the default --max-utterance-length
CLOSE_NORMAL = 1000
CLOSE_MESSAGE_TOO_BIG = 1009


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--server-addr", type=str, default="localhost", help="Server address"
    )
    parser.add_argument(
        "--server-port", type=int, default=6006, help="Server port"
    )
    return parser.parse_args()


def header(sample_rate: int, byte_size: int) -> bytes:
    """The first 8 bytes of a binary message."""
    return struct.pack("<ii", sample_rate, byte_size)


def audio(num_bytes: int) -> bytes:
    """num_bytes bytes of float32 silence."""
    return b"\x00" * num_bytes


def connect(server_addr: str, server_port: int):
    return websockets.connect(f"ws://{server_addr}:{server_port}")


async def decode(ws, pieces) -> str:
    """Send ``pieces`` as binary messages and return the server's reply."""
    for piece in pieces:
        await ws.send(piece)
    reply = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
    json.loads(reply)  # it should be JSON
    return reply


async def reject(server_addr, server_port, messages, expected_code, what):
    """
    Send ``messages``, expect the server to close the connection with
    ``expected_code``, then check that the server is still alive.
    """
    async with connect(server_addr, server_port) as ws:
        for message in messages:
            await ws.send(message)
        try:
            reply = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
        except asyncio.TimeoutError:
            raise AssertionError(f"{what}: the server did not close the connection")
        except websockets.exceptions.ConnectionClosed as ex:
            assert ex.rcvd is not None, (
                f"{what}: closed without a close frame. The server has probably crashed"
            )
            assert ex.rcvd.code == expected_code, (
                f"{what}: expected close code {expected_code}, "
                f"got {ex.rcvd.code} ({ex.rcvd.reason})"
            )
            print(f"OK: {what}: closed with {ex.rcvd.code} ({ex.rcvd.reason})")
        else:
            raise AssertionError(
                f"{what}: the server accepted the payload and replied {reply}"
            )
    async with connect(server_addr, server_port) as ws:
        await decode(ws, [header(SAMPLE_RATE, VALID_BYTE_SIZE) + audio(VALID_BYTE_SIZE)])
    print(f"OK: {what}: the server is still alive")


async def run(server_addr, server_port):
    big = audio(4096)

    # Each entry: (messages to send, expected close code, description)
    cases = [
        ([header(SAMPLE_RATE, 16) + big], CLOSE_MESSAGE_TOO_BIG,
         "more bytes than announced, in the first message"),
        ([header(SAMPLE_RATE, 16), big], CLOSE_MESSAGE_TOO_BIG,
         "more bytes than announced, in a later message"),
        ([header(SAMPLE_RATE, 16), audio(15), audio(2)], CLOSE_MESSAGE_TOO_BIG,
         "one byte more than announced, in a later message"),
        # Used to throw std::length_error from data.resize(), uncaught
        ([header(SAMPLE_RATE, -1) + audio(16)], CLOSE_NORMAL,
         "negative announced byte size"),
        # Used to copy the audio to nullptr
        ([header(SAMPLE_RATE, 0) + audio(16)], CLOSE_NORMAL,
         "zero announced byte size"),
        ([header(0, VALID_BYTE_SIZE) + audio(VALID_BYTE_SIZE)], CLOSE_NORMAL,
         "zero sample rate"),
        # byte size not a multiple of sizeof(float): it would decode
        # with its trailing bytes silently dropped
        ([header(SAMPLE_RATE, 17) + audio(17)], CLOSE_NORMAL,
         "byte size not a multiple of 4"),
        # sample rate above the accepted audio bound: the int32_t limit
        # computation used to overflow for such rates
        ([header(2000000, VALID_BYTE_SIZE) + audio(VALID_BYTE_SIZE)],
         CLOSE_NORMAL, "sample rate above 384000"),
        # The second message tries to land before the close handshake
        # completes (timing dependent); only the close and the server's
        # health are checked.
        ([header(SAMPLE_RATE, TOO_LARGE_BYTE_SIZE),
          header(SAMPLE_RATE, 16) + audio(8)],
         CLOSE_MESSAGE_TOO_BIG, "announced byte size above the limit"),
    ]
    for messages, code, what in cases:
        await reject(server_addr, server_port, messages, code, what)

    # Valid requests must still be decoded: an exact fit in one message
    async with connect(server_addr, server_port) as ws:
        reply = await decode(
            ws, [header(SAMPLE_RATE, VALID_BYTE_SIZE) + audio(VALID_BYTE_SIZE)]
        )
    print(f"OK: exact fit in one message: {reply}")

    # An exact fit in 1024-byte chunks, twice on one connection like
    # offline-websocket-client-decode-files-sequential.py does
    async with connect(server_addr, server_port) as ws:
        for _ in range(2):
            buf = header(SAMPLE_RATE, VALID_BYTE_SIZE) + audio(VALID_BYTE_SIZE)
            while len(buf) > 1024:
                await ws.send(buf[:1024])
                buf = buf[1024:]
            await decode(ws, [buf] if buf else [])
    print("OK: exact fit in chunks, two files on one connection")


async def main():
    args = get_args()
    await run(args.server_addr, args.server_port)
    print("All tests passed")


if __name__ == "__main__":
    asyncio.run(main())
