#!/usr/bin/env bash
# launch.sh NAME PORT [extra settings...]  -- current-code training with the Example-1 command
NAME=$1; PORT=$2; shift 2
cd ${TREE:-/home/florian/Documents/INI/f1tenth_development_gym}
rm -rf TrainingLite/rl_racing/models/$NAME
PYTHONPATH=${TREE:+$TREE/sim:$TREE} PYTHONNOUSERSITE=1 nohup timeout 2400 /home/florian/miniconda3/envs/f1t/bin/python TrainingLite/rl_racing/run_training.py \
  --auto-start-client --port $PORT --batch-size 1024 --learning-rate 3e-4 --discount-factor 0.99 \
  --gradient-steps 32 --SAC_TARGET_UTD ${UTD:-0.5} --SAC_UDT_REF_SIM_FREQUENCY ${REF_HZ:-500} --SAVE_RECORDINGS False --SAC_CHECKPOINT_FREQUENCY 500000 \
  --CONTROLLER sac_agent --SIMULATION_LENGTH ${STEPS:-150000} --WEB_RENDER_AUTO_OPEN False --RENDER_MODE None \
  --save-model-name $NAME "$@" > /home/florian/Documents/INI/f1tenth_development_gym/TrainingLite/rl_racing/tuning_tools/logs/$NAME.log 2>&1 &
echo $! > /home/florian/Documents/INI/f1tenth_development_gym/TrainingLite/rl_racing/tuning_tools/logs/$NAME.pid; echo "started $NAME on port $PORT"
