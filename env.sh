#!/usr/bin/env bash
source /opt/ros/humble/setup.bash
if [ -f /opt/use_py310_for_humble.sh ]; then
    source /opt/use_py310_for_humble.sh
fi
for setup_file in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do
    if [ -f "$setup_file" ]; then
        source "$setup_file"
    fi
done
unset PYTHONNOUSERSITE
unset RMW_IMPLEMENTATION
unset ROS_DOMAIN_ID
export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/robbyant/dynamic_participant.xml
# Do not put ~/.local site-packages on PYTHONPATH: it holds a CPU torch that
# would shadow the venv's torch and break its torchvision. The venv reaches
# rframe there through r2_robot_image.pth, after its own packages.
export PYTHONPATH="/home/robot/RLinf-r2${PYTHONPATH:+:${PYTHONPATH}}"
