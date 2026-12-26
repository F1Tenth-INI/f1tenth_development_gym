"""Training on a server (MPPI_CAD_TRAINER = 'server'): the car streams its states and commands, the server trains the residual on them (e.g. on
a GPU) and streams the model back once per second of driving, ready for the C rollouts. The car keeps driving with the last model it
received; until the first one it uses Pacejka alone.

Server (desktop):
    python -m Control_Toolkit_ASF.Controllers.MPPICAD.remote --port 5077 --device cuda
Car: Settings.MPPI_CAD_TRAINER = 'server', MPPI_CAD_SERVER_HOST / MPPI_CAD_SERVER_PORT. The car's config (config/live_residual.yaml) and car
parameters are sent to the server, so nothing has to be configured there; only the model files are chosen there (--load, --save).
No authentication or encryption: only for a trusted network.

Framing as TrainingLite/rl_racing/tcp_utilities.py (4-byte big-endian length + JSON, numpy arrays as base64 blobs).
client -> server   hello {session, cfg, car_params, dt, substeps, memory}
                   rows {k: (N,), s: (N, 10), u: (N, 2)}       control steps, states, applied commands
server -> client   model {ResidualModel.export(), info}
One client at a time. After a lost connection the training goes on where it was; a new run of the car starts a new model (or from --load).
"""
from __future__ import annotations

import argparse
import json
import queue
import socket
import struct
import threading
import time
import uuid

import numpy as np

from TrainingLite.rl_racing.tcp_utilities import blob_to_np, np_to_blob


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
    """Car side, same interface as live_trainer.LiveTrainer (add, close, fits, last): rows are sent in batches from a
    background thread, received models are passed to publish. Reconnects if the server goes away."""

    def __init__(self, publish, host, port, cfg, car_params, dt=0.04, substeps=2, memory=None, batch=5):
        self.publish, self.addr, self.batch = publish, (host, int(port)), batch
        self.hello = dict(type="hello", session=uuid.uuid4().hex, cfg=cfg, car_params=[float(v) for v in car_params], dt=dt, substeps=substeps, memory=memory)
        self.use_after = float(cfg["driving"]["use_after_s"])
        self.q = queue.Queue(maxsize=100000)
        self.fits, self.last, self._stop = 0, {}, False
        self.connected = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, k, state, command):
        try:
            self.q.put_nowait((int(k), np.array(state, np.float32), np.array(command, np.float32)))
        except queue.Full:
            pass

    def _receiver(self, sock):
        try:
            while not self._stop:
                msg = recv(sock)
                if msg.get("type") == "model":
                    info = msg.get("info", {})
                    if info.get("driven_s", 0) < min(self.last.get("driven_s", 0), self.use_after):
                        continue                           # restarted server: keep the old model until the new one has seen enough
                    self.publish({k: blob_to_np(v) if isinstance(v, dict) else v for k, v in msg["model"].items()})
                    self.fits += 1
                    self.last = info
                    if self.fits % 10 == 1:
                        print(f"[residual] model {self.fits} from the server: {self.last}", flush=True)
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
                print(f"[residual] connected to the training server {self.addr}", flush=True)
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
                        k, s, u = (np.array(a) for a in zip(*pending))
                        send(sock, dict(type="rows", k=np_to_blob(k.astype(np.int64)), s=np_to_blob(s), u=np_to_blob(u)))
                        pending = []
            except OSError:
                pass
            self.connected = False
            try:
                sock.close()
            except OSError:
                pass
            print("[residual] training server connection lost, reconnecting", flush=True)

    def close(self):
        self._stop = True


def serve(port, device, threads, load=None, save=None):
    from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import LiveTrainer
    import torch
    torch.set_num_threads(threads)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"training server on port {port}, device {device}", flush=True)
    trainer, session, out = None, None, {}

    def publish(e):
        model = {k: np_to_blob(np.ascontiguousarray(v, np.float32)) if isinstance(v, np.ndarray) else v for k, v in e.items()}
        try:
            send(out["conn"], dict(type="model", model=model, info=trainer.last if trainer else {}))
        except (OSError, KeyError):                        # car not connected at the moment: it gets the next model
            pass
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            hello = recv(conn)
            out["conn"] = conn
            if hello["session"] != session:
                if trainer is not None:
                    trainer.close()
                trainer, session = None, hello["session"]
                hello["cfg"]["files"].update(load=load, save=save)      # never paths from the network
                print(f"client {addr}: new model {hello['cfg']['model']}, memory {hello['memory']}", flush=True)
                trainer = LiveTrainer(publish, hello["cfg"], hello["car_params"], hello["dt"], hello["substeps"], device=device,
                                      threads=threads, memory=hello["memory"])
            else:
                print(f"client {addr} is back, the training goes on", flush=True)
            while True:
                msg = recv(conn)
                if msg.get("type") == "rows":
                    for k, s, u in zip(blob_to_np(msg["k"]), blob_to_np(msg["s"]), blob_to_np(msg["u"])):
                        trainer.add(int(k), s, u)
        except (OSError, ConnectionError, ValueError, KeyError) as e:
            print(f"client {addr} gone ({e})", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5077)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--load", help="saved model (.pt) to start from")
    ap.add_argument("--save", help="file (.pt) the current model is written to")
    a = ap.parse_args()
    serve(a.port, a.device, a.threads, a.load, a.save)
