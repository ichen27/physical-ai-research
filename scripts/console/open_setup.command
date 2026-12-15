#!/bin/zsh
# Optional macOS client shortcut for an editor on another computer.
set -eu
port="${OMX_SETUP_PORT:-18968}"
host="${OMX_SSH_HOST:-mini}"
url="http://127.0.0.1:$port/"
function setup_available {
  /usr/bin/curl -fsS --max-time 3 "$url" 2>/dev/null | /usr/bin/grep -q 'Understudy · Position setup'
}
if ! setup_available; then
  /usr/bin/ssh -fNT -S none -o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=6 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L "127.0.0.1:$port:127.0.0.1:$port" "$host"
fi
if ! setup_available; then
  echo 'The setup page is unavailable. Check the simulator and the SSH connection.' >&2
  exit 1
fi
/usr/bin/open "$url"
