"""CAD training on a server (MPPI_CAD_TRAINER = 'server'): the car streams its transitions, the server fits the CAD
encoder (e.g. on a GPU, on the whole memory) and streams every fitted model back: encoder weights, normalization
and the encoded memory (keys, residuals, densities), i.e. everything the C inference needs. The car keeps driving
with the last model it received; until the first one it uses Pacejka alone.

Server (desktop):
    python -m Control_Toolkit_ASF.Controllers.MPPICAD.remote --port 5077 --device cuda
Car: Settings.MPPI_CAD_TRAINER = 'server', MPPI_CAD_SERVER_HOST / MPPI_CAD_SERVER_PORT.

Framing as TrainingLite/rl_racing/tcp_utilities.py (4-byte big-endian length + JSON, numpy arrays as base64 blobs).
client -> server   hello {memory, train_set, min_transitions, refit_every, steps, patience}
                   transitions {x: (N, 18), y: (N, 5), t: (N,)}
server -> client   model {M, d, h, T, W1, b1, W2, b2, xm, xs, ym, ys, K, V, dens, info}
One client at a time; a new connection starts a new memory.
"""
from __future__ import annotations

import argparse
import json
import queue
import socket
import struct
import threading
import time

import numpy as np

from TrainingLite.rl_racing.tcp_utilities import blob_to_np, np_to_blob

ARRAYS = ("W1", "b1", "W2", "b2", "xm", "xs", "ym", "ys", "K", "V", "dens")


def send(sock, msg):
    payload = json.dumps(msg, separators=(",", ":")).encode()
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def recv(sock):
    def exactly(n):
        b = bytearray()
        while len(b) < n:
            chunk = sock.recv(n - len(b))
            if not chunk:
                raise ConnectionError("closed")
            b.extend(chunk)
        return bytes(b)
    (n,) = struct.unpack(">I", exactly(4))
    return json.loads(exactly(n))


class RemoteTrainer:
    """Car side, same interface as cad.LiveTrainer (add, close, fits, last): transitions are sent in batches from a
    background thread, received models are passed to publish. Reconnects if the server goes away."""

    def __init__(self, publish, host, port, memory=1000, min_transitions=150, refit_every=100, steps=2000,
                 patience=20, train_set=None, batch=25):
        self.publish, self.addr, self.batch = publish, (host, int(port)), batch
        self.hello = dict(type="hello", memory=int(memory), train_set=int(train_set or 10 ** 9),
                          min_transitions=int(min_transitions), refit_every=int(refit_every), steps=int(steps),
                          patience=int(patience))
        self.q = queue.Queue(maxsize=100000)
        self.fits, self.last, self._stop = 0, {}, False
        self.connected = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, x, y, t):
        try:
            self.q.put_nowait((x, y, t))
        except queue.Full:
            pass

    def _receiver(self, sock):
        try:
            while not self._stop:
                msg = recv(sock)
                if msg.get("type") == "model":
                    e = {k: blob_to_np(msg[k]) for k in ARRAYS}
                    e.update(M=int(msg["M"]), d=int(msg["d"]), h=int(msg["h"]), T=float(msg["T"]))
                    self.publish(e)
                    self.fits += 1
                    self.last = msg.get("info", {})
                    print(f"[CAD] model {self.fits} from the server: {self.last}", flush=True)
        except (OSError, ConnectionError, ValueError):
            pass

    def _run(self):
        pending = []
        while not self._stop:
            try:
                sock = socket.create_connection(self.addr, timeout=2.0)
                sock.settimeout(None)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                send(sock, self.hello)
                self.connected = True
                print(f"[CAD] connected to the training server {self.addr}", flush=True)
            except OSError:
                time.sleep(1.0)
                continue
            rx = threading.Thread(target=self._receiver, args=(sock,), daemon=True)
            rx.start()
            try:
                while not self._stop and rx.is_alive():
                    try:
                        pending.append(self.q.get(timeout=0.2))
                    except queue.Empty:
                        pass
                    if len(pending) >= self.batch:
                        x, y, t = (np.array(a) for a in zip(*pending))
                        send(sock, dict(type="transitions", x=np_to_blob(x.astype(np.float32)),
                                        y=np_to_blob(y.astype(np.float32)), t=np_to_blob(t.astype(np.int64))))
                        pending = []
            except OSError:
                pass
            self.connected = False
            try:
                sock.close()
            except OSError:
                pass
            print("[CAD] training server connection lost, reconnecting", flush=True)

    def close(self):
        self._stop = True


def serve(port, device, threads):
    from Control_Toolkit_ASF.Controllers.MPPICAD.cad import LiveTrainer
    import torch
    torch.set_num_threads(threads)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"CAD training server on port {port}, device {device}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        lock = threading.Lock()
        try:
            hello = recv(conn)
            print(f"client {addr}: {hello}", flush=True)

            def publish(e, conn=conn):
                msg = dict(type="model", M=int(e["M"]), d=int(e["d"]), h=int(e["h"]), T=float(e["T"]),
                           info=trainer.last, **{k: np_to_blob(np.ascontiguousarray(e[k], np.float32)) for k in ARRAYS})
                with lock:
                    send(conn, msg)
            trainer = LiveTrainer(publish, memory=hello["memory"], min_transitions=hello["min_transitions"],
                                  refit_every=hello["refit_every"], steps=hello["steps"], patience=hello["patience"],
                                  threads=threads, device=device, train_set=hello["train_set"])
            while True:
                msg = recv(conn)
                if msg.get("type") == "transitions":
                    for x, y, t in zip(blob_to_np(msg["x"]), blob_to_np(msg["y"]), blob_to_np(msg["t"])):
                        trainer.add(x, y, int(t))
        except (OSError, ConnectionError, ValueError) as e:
            print(f"client {addr} gone ({e})", flush=True)
        finally:
            try:
                trainer.close()
            except NameError:
                pass
            conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5077)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    serve(a.port, a.device, a.threads)
