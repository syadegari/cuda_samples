#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
revision=fc5b2a53e2f6a03b611ea0abf0a0176ee6b8042f
if [[ ! -d .upstream/.git ]]; then
    git init -q .upstream
    git -C .upstream remote add origin https://github.com/interTwin-eu/itwinai.git
    git -C .upstream fetch -q --depth 1 origin "$revision"
    git -C .upstream checkout -q --detach "$revision"
fi
test "$(git -C .upstream rev-parse HEAD)" = "$revision"
python3.12 -m venv .venv
.venv/bin/pip install uv==0.13.10
.venv/bin/uv pip install --python .venv/bin/python -r requirements-local.txt './.upstream[torch]'
