#!/bin/bash
# usage: run_eval.sh <hsv|nn>   (spec v2.0: seeds 0-29, T=40 s, fresh sim)
F=$1
[ "$F" = hsv ] || [ "$F" = nn ] || { echo "usage: $0 hsv|nn"; exit 1; }
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
mkdir -p ~/runs
if pgrep -f "lib/follower_bot/(hsv|nn)_follower" > /dev/null; then
    echo "ABORT: a follower node is already running:"; pgrep -fa "lib/follower_bot/(hsv|nn)_follower"; exit 1
fi
if [ -f ~/runs/${OUT:-eval}.csv ] && grep -q "^$F," ~/runs/${OUT:-eval}.csv; then
    echo "ABORT: ~/runs/${OUT:-eval}.csv already has $F rows"; exit 1
fi
if pgrep -f "ign gazebo|parameter_bridge" > /dev/null; then echo "ABORT: sim processes still running"; exit 1; fi
cd ~/ros2_ws/src/follower_bot
ros2 launch follower_bot sim.launch.py gui:=false > ~/runs/sim_$F.log 2>&1 &
SIM=$!
sleep 20
ros2 run follower_bot ${F}_follower > ~/runs/node_$F.log 2>&1 &
NODE=$!
for i in $(seq 1 30); do
    P=$(ros2 topic info /cmd_vel | grep -i "publisher count" | awk '{print $3}')
    [ "$P" = 1 ] && break
    sleep 1
done
echo "node up after ~$i s"
P=$(ros2 topic info /cmd_vel | grep -i "publisher count" | awk '{print $3}')
echo "cmd_vel publishers: $P (must be 1)"
if [ "$P" = 1 ]; then
    python3 tools/episode.py --follower $F --seeds $(seq 0 29) --T 40 --out ~/runs/${OUT:-eval}.csv
else
    echo "ABORT: not running episodes"
fi
kill $NODE; pkill -f "lib/follower_bot/${F}_follower"; kill $SIM; sleep 4
pkill -f "ign gazebo"; pkill -f parameter_bridge; sleep 4
pkill -9 -f "ign gazebo"; pkill -9 -f parameter_bridge; sleep 2
echo "done $F"
