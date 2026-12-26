"""Trains the residual on recorded drives exactly as it would be trained live on the car, and reports how well it predicts what comes next.

    python -m Control_Toolkit_ASF.Controllers.MPPICAD.replay RECORDING.csv [MORE.csv ...] --model cad --device cuda --save model.pt

The recordings are played in the given order; per second of driving the trainer gets the new control steps and makes its gradient steps.
Every 30 s of driving the model predicts the following 30 s, which it has not seen: mean position error 0.5, 1 and 2 s ahead, Pacejka
alone and with the residual. The saved model can be driven with (`files.load` in config/live_residual.yaml).
Recordings: CSV files of the gym or the car (columns angular_vel_z, linear_vel_x, linear_vel_y, pose_*, angular_control, translational_control).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import LiveTrainer, Recording, load_config
from Control_Toolkit_ASF.Controllers.MPPICAD.residual_model import Pacejka
from utilities.car_files.vehicle_parameters import VehicleParameters


def read(path, pacejka, delay_steps, steering):
    """states (N, 10) and applied commands (N, 2)"""
    d = pd.read_csv(path, comment="#")
    th = d.pose_theta.values
    sent = d[["angular_control", "translational_control"]].values.astype(np.float32)
    U = np.concatenate([np.zeros((delay_steps, 2), np.float32), sent])[:len(sent)]
    S = np.stack([d.angular_vel_z, d.linear_vel_x, d.linear_vel_y, th, np.cos(th), np.sin(th), d.pose_x, d.pose_y, 0 * th, d.steering_angle], 1).astype(np.float32)
    if steering == "model":                                # as mppi_cad_planner: servo model driven by the applied commands
        servo, s_min, s_max, sv_min, sv_max = pacejka.p[15:20]
        sdl, gain, delta = pacejka.p[25], pacejka.p[31], float(S[0, 9])
        for i in range(len(S)):
            S[i, 9] = delta
            for _ in range(pacejka.n):
                diff = float(U[i, 0]) * gain - delta
                rate = min(max(diff * servo if abs(diff) > sdl else 0.0, sv_min), sv_max)
                delta = min(max(delta + pacejka.h * rate, s_min), s_max)
    return S, U


@torch.no_grad()
def errors(model, full, rows, dt):
    """mean position error 0.5, 1, 2 s ahead from every start in rows, without (row 1) and with the model (row 2)"""
    H = int(round(2.0 / dt))
    ok = np.concatenate([[0], np.cumsum(full.ok)])
    st = np.array([i for i in range(max(rows[0], 3), min(rows[1], len(full.ok) - H)) if ok[i + H] - ok[i - 3] == H + 3], int)
    if len(st) < 20:
        return None
    out = []
    for m in (None, model):
        e = []
        for i in range(0, len(st), 500):
            b = full.batch(np.arange(len(st[i:i + 500])), H, st[i:i + 500])
            if m is None:
                s, tr = b["hist"][-1], []
                for k in range(H):
                    s = full.pacejka(s, b["cmds"][:, k + 2])[0]
                    tr.append(s)
                tr = torch.stack([b["hist"][-1]] + tr, 1)
            else:
                tr = m.rollout(b["pacejka"], b["hist"], b["cmds"], H)[0]
            e.append(torch.hypot(tr[..., 6] - b["target"][..., 3], tr[..., 7] - b["target"][..., 4]))
        e = torch.nan_to_num(torch.cat(e), nan=5.0).clamp(max=5.0)
        out.append([float(e[:, int(round(t / dt))].mean()) for t in (0.5, 1.0, 2.0)])
    return len(st), out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--model", choices=("cad", "mlp"), help="default: as in the config")
    ap.add_argument("--config")
    ap.add_argument("--car", default="yokomo1_sysid_car_parameters.yml", help="car file (utilities/car_files) of the Pacejka model")
    ap.add_argument("--delay", type=float, default=0.08, help="[s] from sending a command to its effect")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--minutes", type=float, default=1e9, help="stop after this much driving")
    ap.add_argument("--save")
    a = ap.parse_args()
    cfg, dt = load_config(a.config), 0.04
    cfg["model"] = a.model or cfg["model"]
    cfg["files"]["save"] = a.save or cfg["files"]["save"]
    cp = [float(v) for v in VehicleParameters(a.car).to_np_array()]
    rows, k = [], 0
    for f in a.recordings:
        S, U = read(f, Pacejka(cp, dt), int(round(a.delay / dt)), cfg["data"]["steering_angle"])
        rows += list(zip(range(k, k + len(S)), S, U))
        k += len(S) + 1000                                 # gap: nothing reaches from one recording into the next
    rows = rows[:int(a.minutes * 60 / dt)]
    tr = LiveTrainer(lambda e: None, cfg, cp, dt, device=a.device, background=False)
    full = Recording(cfg, Pacejka(cp, dt), tr.dev)
    full.add(*(np.array(v) for v in zip(*rows)))
    n, block = tr.per_second, 30 * tr.per_second
    print(f"{len(a.recordings)} recordings, {len(rows) * dt / 60:.1f} min, {len(full)} usable transitions, model {cfg['model']}, {a.device}\n"
          "mean position error [m] in the next 30 s of driving, 0.5 / 1 / 2 s ahead", flush=True)
    late = []
    for i in range(0, len(rows), n):
        if len(rows[i:i + n]) > 1:
            tr.advance(rows[i:i + n])
        if (i + n) % block == 0 and tr.learner is not None:
            e = errors(tr.learner.model, full, (i + n, i + n + block), dt)
            if e:
                late.append((e[0], *np.array(e[1])))
                f = lambda v: " / ".join(f"{x:.3f}" for x in v)   # noqa: E731
                print(f"after {(i + n) * dt / 60:5.1f} min: Pacejka {f(e[1][0])}   + {cfg['model']} {f(e[1][1])}   ({tr.last.get('train_ms')} ms per second of driving)", flush=True)
    tr.close()
    late = late[len(late) // 2:]
    if late:
        w = np.array([x[0] for x in late], float)
        p, m = (sum(wi * x[j] for wi, x in zip(w, late)) / w.sum() for j in (1, 2))
        print("mean over the second half of the driving: Pacejka", p.round(3), f" + {cfg['model']}", m.round(3))


if __name__ == "__main__":
    main()
