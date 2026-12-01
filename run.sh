#!/usr/bin/env sh
# macOS/Linux launcher: ./run.sh (or "sh run.sh"); extra arguments are passed to run.py.
cd "$(dirname "$0")" || exit 1
for py in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    exec "$py" run.py "$@"
  fi
done
echo "Python 3.10+ was not found. Install it and run this again." >&2
exit 1
