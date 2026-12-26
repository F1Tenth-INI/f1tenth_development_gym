"""fixed input / residual scales for the online runs, from the older IPZ53 recording (DATA_SESSION=IPZ53 VYSTATE=1)"""
import sys; sys.argv = ["x", "/tmp/sc"]
exec(compile(open("core.py").read(), "core.py", "exec"), globals())
np.savez("scales53_vy.npz", **{f"{a}{l}": getattr(Mo.Norm(Xp[l], Yp), a) for l in (2, 3) for a in ("xm", "xs", "ym", "ys")}); n = Mo.Norm(Xp[3], Yp); print("RES 53", n.xm[:6].round(3), n.xs[:6].round(3), n.ym.round(4), n.ys.round(4))
