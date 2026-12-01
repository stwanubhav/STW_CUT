#!/usr/bin/env bash
# PeakCut 24x7 Server Runner for Linux VPS / Dedicated Server
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$DIR"

echo "=================================================================="
echo " Starting PeakCut Studio 24x7"
echo " Server Address: http://195.123.189.237:25812"
echo "=================================================================="

PYTHON_CMD="python3"
if ! command -v python3 &>/dev/null; then
    PYTHON_CMD="python"
fi

exec $PYTHON_CMD -u server.py
