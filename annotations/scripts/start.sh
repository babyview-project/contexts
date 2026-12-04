#!/usr/bin/env bash
# Start the server (`npm start`), passing any arguments on to server.js.
#
# Reading the SSL certificate (credentials/*.pem -> Let's Encrypt files) needs the ssl-cert group.
# A shell opened before you joined the group doesn't have it, so in that case rerun under `sg`.
# Machines without an ssl-cert group just start node, and the server falls back to plain HTTP.

set -euo pipefail
cd "$(dirname "$0")/.."

if getent group ssl-cert >/dev/null && ! id -nG | tr ' ' '\n' | grep -qx ssl-cert; then
  exec sg ssl-cert -c "$(printf '%q ' node server.js "$@")"
fi
exec node server.js "$@"
