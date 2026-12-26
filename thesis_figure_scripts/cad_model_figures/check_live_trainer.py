"""Is the trainer of the car (Control_Toolkit_ASF/Controllers/MPPICAD) the one of the thesis? Same recording, same fitted Pacejka model, same seeds:

    ./run.sh check cad|mlp [SECONDS]

1. the saved thesis model, copied into the car's ResidualModel, must predict the same 2 s rollouts;
2. the car's Learner is trained on the first 10 minutes from scratch, in the order of train_cad.py / train_mlp_gp.py; its error on the test
   stretch is printed next to that of the saved thesis model.
"""
import os, sys, time
KIND, SECONDS = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600; sys.argv = ["x", "/tmp/check"]
exec(compile(open("core.py").read(), "core.py", "exec"), globals())
from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import Learner, load_config  # noqa: E402

Z = np.load("scales53_vy.npz"); trow = rec["t_min"] * 60.0
cfg = load_config(); cfg["model"] = KIND; cfg["training"]["seed"] = SEED
cfg["data"].update(input_mean=Z["xm3"].tolist(), input_std=Z["xs3"].tolist()); cfg["offset_network"]["noise_levels"] = SIG6.tolist()   # unrounded
ys = Yp[trow[pool] < 10].std(0)
MEAS = torch.cat([REC, VYT[:, None]], 1)


def fitted_pacejka(state, command, aux):
    """the thesis' ground model: fitted Pacejka with its delay line and motor lag, driven by the commands as sent"""
    buf, a_act, U, k = aux
    car, buf, a_act = PHYS(state, buf, a_act, U[:, k], torch.zeros(len(state), 6, device=DEV))
    return car, (buf, a_act, U, k + 1)


def batch(W, H):
    s = W["starts"]
    return dict(t=s, hist=[W["prev2"], W["prev1"], W["car"]], cmds=CMD[s[:, None] + torch.arange(-2, H, device=DEV)],
                target=MEAS[s[:, None] + torch.arange(H + 1, device=DEV)], pacejka=fitted_pacejka, aux=(W["buf"], W["a_act"], W["U"], 0))


@torch.no_grad()
def paths(model):
    out = []
    for i in range(0, len(EVS), 250):
        W = windows(EVS[i:i + 250], HE); b = batch(W, HE)
        out.append(model.rollout(b["pacejka"], b["hist"], b["cmds"], HE, b["aux"])[0])
    return torch.cat(out)


def error(P):
    s = torch.as_tensor(EVS, device=DEV)
    e = torch.hypot(P[:, -1, 6] - REC[s + HE, 3], P[:, -1, 7] - REC[s + HE, 4]).cpu().numpy(); e = np.where(np.isfinite(e), e, 5)
    return f"mean {np.minimum(e, 5).mean():.3f} median {np.median(e):.3f}"


# 1. thesis model in the car's code
old = torch.load("trained_models/cad_set_s0_600s.pt" if KIND == "cad" else f"trained_models/mlp_off_s{SEED}_10min.pt", map_location=DEV, weights_only=False); old.memsel = None
new = Learner(cfg, ys, DEV).model
with torch.no_grad():
    for a, b in ((new.net, old.enc if KIND == "cad" else old.net), (new.offset, old.start)):
        for p, q in zip(a.parameters(), b.parameters()): p.copy_(q)
    new.xm.copy_(old.xm), new.xs.copy_(old.xs), new.ys.copy_(old.ys)
    if KIND == "cad": new.set_memory(old.Xmem, old.V, old.t_mem)
    A = torch.cat([rollout(old, windows(EVS[i:i + 250], HE), HE, 1, sample=False)[0] for i in range(0, len(EVS), 250)]); B = paths(new); old._cache = None
print(f"1. saved thesis model, thesis code: {error(A)}; the car's code: {error(B)}; largest difference of the 2 s positions "
      f"{(A - B)[..., 6:8].abs().max():.1e} m, median over the rollouts {(A - B)[..., 6:8].abs().amax((1, 2)).median():.1e} m", flush=True)

# 2. training from scratch with the car's Learner
L = Learner(cfg, ys, DEV); X = (f32(Xp[3]) - L.model.xm) / L.model.xs; V = f32(Yp) / L.model.ys; tt = torch.tensor(pool, device=DEV)
S_ = set(pool.tolist()); st = np.array([i for i in pool.tolist() if all(i + k in S_ for k in range(-LAG, HM + 1))])
Wt = windows(st, HM); tend = trow[st] + (HM + 1) * 0.04; seen = 0; T0 = time.time()
get = lambda ix, H: batch({k: v[ix.to(DEV)] for k, v in Wt.items()}, H)
for sec in range(1, SECONDS + 1):
    nw, nm = int(np.searchsorted(tend, sec)), int(np.searchsorted(trow[pool] + 0.04, sec))
    if KIND == "cad" and nm > seen: L.remember(X, V, tt, range(seen, nm), 3000); seen = nm
    if nw >= 48 and sec >= 10:
        for _ in range(5): L.step(nw, get)
    if sec % 30 == 0 or sec == SECONDS: print(f"2. {sec / 60:5.2f} min, {nm} transitions, {L.steps} gradient steps, 2 s error {error(paths(L.model))}  ({time.time() - T0:.0f} s)", flush=True)
