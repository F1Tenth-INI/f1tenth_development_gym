#!/usr/bin/env bash
# queue.sh JOBFILE MAXPAR : each line "ENVVARS NAME PORT [extra args]" run via launch.sh, MAXPAR at a time
S=/home/florian/Documents/INI/f1tenth_development_gym/TrainingLite/rl_racing/tuning_tools/logs
JOBS=$1; MAXPAR=${2:-2}
running=()
while IFS= read -r line; do
  [ -z "$line" ] && continue
  while true; do
    alive=(); for n in "${running[@]}"; do kill -0 $(cat $S/$n.pid 2>/dev/null) 2>/dev/null && alive+=("$n"); done
    running=("${alive[@]}"); [ ${#running[@]} -lt $MAXPAR ] && break; sleep 5
  done
  eval "set -- $line"
  envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  name=$1
  env "${envs[@]}" /home/florian/Documents/INI/f1tenth_development_gym/TrainingLite/rl_racing/tuning_tools/launch.sh "$@"
  running+=("$name"); sleep 20
done < "$JOBS"
for n in "${running[@]}"; do while kill -0 $(cat $S/$n.pid 2>/dev/null) 2>/dev/null; do sleep 5; done; done
echo "queue $JOBS done"
