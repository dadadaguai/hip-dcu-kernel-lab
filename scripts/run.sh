#!/usr/bin/env bash
# Run a specific lesson executable.
# Usage: ./scripts/run.sh <lesson_name>
#   lesson_name: e.g. lesson001_hello_hip

set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <lesson_name>"
    echo "Example: $0 lesson001_hello_hip"
    exit 1
fi

LESSON="$1"
EXEC="${BUILD_DIR}/${LESSON}/${LESSON}"

if [ ! -f "${EXEC}" ]; then
    echo "Executable not found: ${EXEC}"
    echo "Run './scripts/build.sh ${LESSON}' first."
    exit 1
fi

echo "=== Running ${LESSON} ==="
${EXEC} "$@"
