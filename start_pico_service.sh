#!/usr/bin/env bash
set -e
source /home/robot/RLinf/env.sh

SERVICE_DIR="/home/robot/pico/roboticsservice"
PUB_DIR="/home/robot/pico/publisher"

if [[ "${1:-}" == "--restart" ]]; then
    pkill -f "[v]r_data_publisher.py" || true
    pkill -f "[R]oboticsServiceProcess" || true
    sleep 1
fi

if ! pgrep -f "[R]oboticsServiceProcess" >/dev/null 2>&1; then
    echo "[1/2] Starting XRoboToolkit PC Service (RoboticsServiceProcess)..."
    (
        cd "$SERVICE_DIR"
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$SERVICE_DIR:$SERVICE_DIR/lib:$SERVICE_DIR/SDK/arm64"
        export QT_PLUGIN_PATH="$SERVICE_DIR/plugins/:${QT_PLUGIN_PATH:-}"
        export QT_QML_PATH="$SERVICE_DIR/qml/:${QT_QML_PATH:-}"
        nohup ./RoboticsServiceProcess >/tmp/robotics_service.log 2>&1 </dev/null &
    )
    sleep 1
else
    echo "[1/2] XRoboToolkit PC Service is running (PID: $(pgrep -f "[R]oboticsServiceProcess"))."
fi

if ! pgrep -f "[v]r_data_publisher.py" >/dev/null 2>&1; then
    echo "[2/2] Starting VR ZeroMQ Publisher on ipc:///tmp/vr_data.ipc ..."
    (
        cd "$PUB_DIR"
        nohup python3 vr_data_publisher.py --config "$PUB_DIR/configs/vr_bridge.yaml" >/tmp/vr_data_publisher.log 2>&1 </dev/null &
    )
    sleep 1
else
    echo "[2/2] VR ZeroMQ Publisher is running (PID: $(pgrep -f "[v]r_data_publisher.py"))."
fi

echo "[OK] PICO service and ZeroMQ publisher are active on r2 (192.168.1.185)."
