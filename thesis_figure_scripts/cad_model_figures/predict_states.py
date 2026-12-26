"""predict.py, but saves the full state (x, y, heading, yaw rate, v_x, v_y) at step 0 (after the offset network) and at 2 s, without the uncertainty parts."""
s = open("predict.py").read(); a = 'if NAME[:2] in ("gp", "ca"):'; assert s.count(a) == 1
b = "np.savez(OUT, starts=ST,"; assert s.count(b) == 1
exec(compile(s.replace(a, "if False:").replace(b, "np.savez(OUT, s0=P[:, 0], s50=P[:, 50], rec0=np.concatenate([R_[ST][:, 3:5], R_[ST][:, 2:3], R_[ST][:, :2], VYREC[ST][:, None]], 1), starts=ST,"), "chapter_state", "exec"), globals())
