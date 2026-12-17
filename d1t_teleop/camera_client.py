"""Receiver for the wrist camera stream (rs_stream on the Go2's onboard PC, see its header for the wire format). 2026-12-08

    cam = CameraClient("192.168.123.18")      # starts a thread
    f = cam.latest()                          # newest Frame or None; never blocks
The JPEG / PNG bytes are kept as received (no decoding here, so no OpenCV dependency).
"""

import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional

HEADER = struct.Struct("<4sIdf8fIIII")


@dataclass
class Frame:
    seq: int
    t_rx: float          # unix time on this PC when the frame was fully received
    t_cam: float         # sender's clock (the onboard PC clock is not synced; use only for intervals)
    depth_unit: float    # metres per depth count
    intrinsics: tuple    # colour fx, fy, cx, cy
    depth_intrinsics: tuple  # depth fx, fy, cx, cy (NOT the same as colour: remap before overlaying)
    width: int
    height: int
    jpeg: bytes          # colour (BGR) as JPEG
    png: bytes           # depth, 16-bit PNG, 0 = no measurement or beyond the sender's far limit (1.0 m)


class CameraClient:
    """Reconnects by itself when the stream stalls or drops (2026-12-16: a stall of > 3 s used to end the thread for good)."""

    def __init__(self, host: str, port: int = 5405, timeout: float = 3.0):
        self._host, self._port, self._timeout = host, port, timeout
        self._sock = self._connect()  # the first connection must work (raises if the sender is not running)
        self._lock = threading.Lock()
        self._frame: Optional[Frame] = None
        self.error: Optional[str] = None
        self.count = 0
        self.reconnects = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self._host, self._port), timeout=self._timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def latest(self) -> Optional[Frame]:
        with self._lock:
            return self._frame

    def age(self) -> float:
        f = self.latest()
        return float("inf") if f is None else time.time() - f.t_rx

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("camera stream closed")
            buf += chunk
        return bytes(buf)

    def _run(self) -> None:
        while True:
            try:
                magic, seq, t_cam, unit, fx, fy, cx, cy, dfx, dfy, dcx, dcy, w, h, jl, pl = HEADER.unpack(self._read(HEADER.size))
                if magic != b"RSF3":
                    raise ConnectionError("bad frame header")
                jpeg, png = self._read(jl), self._read(pl)
                f = Frame(seq, time.time(), t_cam, unit, (fx, fy, cx, cy), (dfx, dfy, dcx, dcy), w, h, jpeg, png)
                with self._lock:
                    self._frame = f
                self.count += 1
                self.error = None
            except Exception as e:  # noqa: BLE001  (reported through .error; the recorder checks age())
                self.error = repr(e)
                try:
                    self._sock.close()
                except OSError:
                    pass
                while True:  # reconnect until the sender answers again
                    time.sleep(1.0)
                    try:
                        self._sock = self._connect()
                        self.reconnects += 1
                        break
                    except OSError as e2:
                        self.error = repr(e2)
