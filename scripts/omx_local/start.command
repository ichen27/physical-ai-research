#!/bin/zsh
set -eu
cd "$(dirname "$0")/../.."
exec "${OMX_PYTHON:-$HOME/understudy/.venv/bin/python}" -u scripts/real_console.py \
  --profile "$PWD/rig.local.json" --calibration "${OMX_CALIBRATION:-$HOME/understudy/calibration.local.json}" \
  --ffmpeg "${OMX_FFMPEG:-$HOME/understudy-camera/ffmpeg}"
