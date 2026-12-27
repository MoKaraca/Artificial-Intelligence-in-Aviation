#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data/slam_vocab /data/sqlite /data/chunks
if [ ! -s /data/slam_vocab/ORBvoc.txt ] && [ -s /opt/orbslam3/ORBvoc.txt ]; then
    echo "[entrypoint] Copying default ORBvoc.txt into /data/slam_vocab/..."
    cp /opt/orbslam3/ORBvoc.txt /data/slam_vocab/ORBvoc.txt
fi

exec python3 -m app.worker
