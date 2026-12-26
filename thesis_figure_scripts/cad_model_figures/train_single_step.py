"""Thesis CAD (train_cad.py) / MLP (train_mlp_gp.py) with the same live training, but on single steps (rollout length 1) and without offset network.   python train_single_step.py cad|mlp OUT.npz"""
import sys
src = open("train_cad.py" if sys.argv[1] == "cad" else "train_mlp_gp.py").read(); a = "H = min(HM, 12 + it * (HM - 12) // 750)"; assert src.count(a) == 1
exec(compile(src.replace(a, "H = HM; assert H == 1 and not START"), "live_1step", "exec"), globals())
