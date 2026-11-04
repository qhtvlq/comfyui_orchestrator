#!/usr/bin/env bash
# Start the orchestrator UI (http://127.0.0.1:8777 by default; see config.json)
cd "$(dirname "$0")"
exec python3 -m orchestrator
