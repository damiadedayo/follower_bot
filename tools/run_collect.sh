#!/bin/bash
OUT=${1:-$HOME/dataset_v1}; N=${2:-3000}; SEED=${3:-2}; PER=${4:-400}
T=$HOME/ros2_ws/src/follower_bot/tools
LOG="$OUT/round_log.txt"
killsim() { pkill -9 -f "ign gazebo"; pkill -9 -f ruby; pkill -9 -f parameter_bridge; pkill -9 -f rviz2; ros2 daemon stop > /dev/null 2>&1; sleep 2; }
stats() { timeout 10 ign topic -e -t /world/follow_world/stats --num 1 | grep real_time_factor; }
r=0
while true; do
  r=$((r+1))
  killsim
  ros2 launch follower_bot sim.launch.py gui:=false > $HOME/sim_round.log 2>&1 &
  if ! timeout 90 ros2 topic echo /world/follow_world/dynamic_pose/info --once > /dev/null 2>&1; then echo "sim not ready"; break; fi
  sleep 3
  echo "round $r start $(date +%T) $(stats)" | tee -a "$LOG"
  python3 $T/collect.py --n $N --seed $SEED --out $OUT --max-new $PER
  code=$?
  echo "round $r end $(date +%T) code $code $(stats) rss: $(ps -eo rss,comm --sort=-rss | sed -n 2,4p | tr '\n' ';')" | tee -a "$LOG"
  python3 $T/probe.py 63 20 | tee -a "$LOG"
  if [ $code -ne 10 ]; then break; fi
done
killsim
echo "driver done, last code $code"
