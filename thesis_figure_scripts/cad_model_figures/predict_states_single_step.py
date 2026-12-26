"""predict_states.py for the single-step models without offset network.   python predict_states_single_step.py cad|mlp OUT"""
s = open("predict_states.py").read(); s = s.replace('open("predict.py").read()', '''open("predict.py").read().replace("assert VYSTATE and START", "assert VYSTATE and not START").replace('"trained_models/cad_set_s0_600s.pt" if NAME == "cad_set" else f"trained_models/{NAME}_10min.pt"', '{"cad": "trained_models/onestep_cad_s0_600s.pt", "mlp": "trained_models/onestep_mlp_s0_10min.pt"}[NAME]')''')
exec(compile(s, "chapter_state_1step", "exec"), globals())
