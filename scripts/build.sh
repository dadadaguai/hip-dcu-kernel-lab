#!/usr/bin/env bash
# Build a specific lesson or all lessons.
# Usage: ./scripts/build.sh [lesson_name]
#   lesson_name: e.g. lesson001_hello_hip
#   If omitted, builds all lessons.

set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

if [ "$#" -eq 0 ]; then
    echo "=== Building all lessons ==="
    cmake "${ROOT_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build . -j"$(nproc)"
else
    LESSON="$1"
    LESSON_DIR="${ROOT_DIR}/lessons/${LESSON}"
    if [ ! -d "${LESSON_DIR}" ]; then
        echo "Error: lesson '${LESSON}' not found (${LESSON_DIR})"
        echo "Available lessons:"
        ls "${ROOT_DIR}/lessons/"
        exit 1
    fi
    echo "=== Building ${LESSON} ==="
    BUILD_SUBDIR="${BUILD_DIR}/${LESSON}"
    mkdir -p "${BUILD_SUBDIR}"
    cd "${BUILD_SUBDIR}"
    cmake "${LESSON_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build . -j"$(nproc)"
fi

echo "=== Build complete ==="
