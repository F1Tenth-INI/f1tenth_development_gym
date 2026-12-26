#!/bin/bash
# Reproduces the CAD figures and the error table of the thesis.
#   ./run.sh figures [OUT_DIR]   predictions of the saved models on the test stretch, then both figures and the table   (default)
#   ./run.sh check cad|mlp      compares the trainer of the car (Control_Toolkit_ASF/Controllers/MPPICAD) with the thesis code and models
#   ./run.sh train [WHICH]       WHICH = rollouts | gp | single_steps, default all: trains the models again (into retrained/, one after the other), then prints their errors
# Needs torch (GPU recommended), jax, pandas, scipy, matplotlib. PYTHON=<interpreter> selects the environment.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
# recording: IPZ20 of 2026-01-16; training = first 10 minutes, test = the rest; vy as recorded
export DATA_SESSION=IPZ20 DATA_LOOP_T0=610.44 STATE=noslip VYSTATE=1 DATA_MINUTES=10 JAX_PLATFORMS=cpu
export PYTHONPATH="$(cd ../.. && pwd)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OFFSET="MS_START=0.01 MS_START_LR=3e-3"                                       # offset network: penalty, learning rate
CAD="CAD_T=0.1 CAD_BANK=3000"                                                 # kernel temperature, memory size
LOSS="MS_LOSS=final_mse MS_PTS=0.2,0.4,0.6,0.8,1 MS_LR=1e-3"                  # rollout loss at 5 points of the 1 s rollout

case "${1:-figures}" in
figures)
  OUT=${2:-figures}; mkdir -p predictions "$OUT"
  for n in pac gp mlp_off_s0 mlp_off_s1 mlp_off_s2 cad_set; do env SEED=0 $OFFSET $CAD $PY predict.py $n predictions/$n.npz; done
  for n in pac gp mlp_off_s0 cad_set; do env SEED=0 $OFFSET $CAD $PY predict_states.py $n predictions/state_$n.npz; done
  for n in mlp cad; do env SEED=0 $CAD $PY predict_states_single_step.py $n predictions/state_onestep_$n.npz; done
  $PY print_error_table.py
  LIM=2 $PY plot_predictions.py "$OUT/cad_prediction_points.pdf" 3 1 0
  $PY plot_epistemic_correlation.py "$OUT/cad_epistemic_gp_correlation.pdf"
  ;;
train)
  mkdir -p retrained; only=${2:-all}
  if [ $only = all ] || [ $only = rollouts ]; then
  env SEED=0 $LOSS $OFFSET $CAD $PY -u train_cad.py cad retrained/cad_set_s0.npz
  for s in 0 1 2; do env SEED=$s $LOSS $OFFSET MS_NOINIT=1 $PY -u train_mlp_gp.py mlp retrained/mlp_off_s$s.npz; done
  fi
  if [ $only = all ] || [ $only = gp ]; then
  env SEED=0 $LOSS $PY -u train_mlp_gp.py gp retrained/gp_s0.npz
  fi
  if [ $only = all ] || [ $only = single_steps ]; then
  env SEED=0 $LOSS MS_H=1 $CAD $PY -u train_single_step.py cad retrained/onestep_cad_s0.npz
  env SEED=0 $LOSS MS_H=1 MS_NOINIT=1 $PY -u train_single_step.py mlp retrained/onestep_mlp_s0.npz
  fi
  ;;
check)
  kind=${2:-cad}; [ $kind = cad ] && extra=$CAD || extra="MS_NOINIT=1"
  env SEED=${SEED:-0} $LOSS $OFFSET $extra $PY -u check_live_trainer.py $kind ${3:-600}
  ;;
*) echo "usage: run.sh figures [OUT_DIR] | train [rollouts|gp|single_steps] | check cad|mlp [SECONDS]"; exit 1 ;;
esac
