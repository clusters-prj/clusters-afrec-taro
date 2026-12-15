#!/bin/sh
# 初回だけ仮想環境を作って依存パッケージを入れ、アフレコソフトを起動する
set -e
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$here/.venv/.ok" ]; then
    python3 -m venv "$here/.venv"
    "$here/.venv/bin/pip" install -r "$here/requirements.txt"
    touch "$here/.venv/.ok"
fi
exec "$here/.venv/bin/python" "$here/afureco.py" "$@"
