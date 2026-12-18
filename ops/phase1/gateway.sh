#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" opt
cd "$M"
export SGLANG_API_KEY=$(cat "$TLS_DIR/engine.key")
gateway=target/debug/ominix-ds4f-cuda
if [[ ${OMX_ARENA:-0} == 1 ]]; then
    gateway=target/release/ominix-ds4f-cuda
    test -x "$gateway"
    digest=$(sha256sum "$gateway" | cut -d' ' -f1)
    test "$digest" = "$(cat "$P/run/gateway-release.sha256")"
    printf '%s %s %s\n' "$(date -u -Is)" "$digest" "$gateway" >> "$P/logs/gateway-release.log"
fi
case ${OMX_CONTEXT:-32768} in
    32768|65536|131072|262144) ;;
    *) echo 'Invalid context budget' >&2; exit 2 ;;
esac
exec "$gateway" --auth-config "$TLS_DIR/auth.json" --sglang-url http://127.0.0.1:31010 --listen 127.0.0.1:18193 --context-limit "${OMX_CONTEXT:-32768}"
