#!/usr/bin/env bash
# Clean build artifacts.
# Usage: ./scripts/clean.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

if [ -d "${BUILD_DIR}" ]; then
    echo "Removing ${BUILD_DIR} ..."
    rm -rf "${BUILD_DIR}"
    echo "Done."
else
    echo "Build directory does not exist."
fi
