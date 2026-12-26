# CAD figures and error table

```bash
./run.sh figures OUT      # predictions of the saved models (4 minutes with a GPU), both figures, the table
./run.sh train            # trains every model again into retrained/ (about 40 minutes); also: train rollouts | gp | single_steps
./run.sh check cad|mlp    # compares the live trainer of the car (Control_Toolkit_ASF/Controllers/MPPICAD) with this code
```

**Experiment**: recording of the physical car on IPZ20 (2026-01-16, 17 minutes, `AnalyseData/PhysicalData/2026_01_16`). The first 10 minutes are played as if driven live; the models learn
from them once per second (GP: fitted at 1, 3, 5, 10 minutes). Then they predict 2 s from every control step of the remaining minutes. All models correct the same Pacejka model,
fitted to the first 10 minutes (`ipz20_fit.json`, made by `fit_pacejka_ipz20.py`).

| file | content |
|---|---|
| `core.py` | data, models, differentiable rollout, offset network, loss; executed by the other scripts. Contains switches of variants that are not in the thesis (off) |
| `train_cad.py`, `train_mlp_gp.py`, `train_single_step.py` | live training: CAD; MLP and GP; both networks on single steps without offset network |
| `predict.py`, `predict_states*.py` | predictions of the test stretch, uncertainty of CAD and GP |
| `plot_predictions.py` (with `lap_selection.py`, `map_drawing.py`), `plot_epistemic_correlation.py`, `print_error_table.py` | figures and table |
| `lldcad.py`, `models.py`, `gpfit.py` | CAD on the functions of `TrainingLite/hwm/models/networks.py`; MLP and GP; GP hyperparameters |
| `data.py`, `ipz20_rec.py`, `plant_core.py`, `torch_ground.py` | recordings, fitted Pacejka model in JAX and torch |
| `make_input_scales.py`, `scales53_vy.npz` | input normalization, from the IPZ53 recording |
| `trained_models/` | the models of the thesis (`torch.load` executes code from such files: only load files you trust) |

**Training again** gives (mean 2 s error on every 4th test start, new / thesis): CAD 0.442 / 0.433 m, MLP (3 seeds) 0.401, 0.462, 0.408 / 0.406, 0.475, 0.425 m, GP 0.554 / 0.554 m, CAD on
single steps 0.687 / 0.687 m, MLP on single steps 0.964 / 0.964 m. The rollout training is not deterministic on a GPU, hence the small differences.
