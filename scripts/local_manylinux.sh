#!/usr/bin/env bash


IMAGE=quay.io/pypa/manylinux2014_x86_64

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# CPython 3.13 is the newest ABI with a NumPy manylinux2014 wheel. Newer
# CPython and free-threaded ABIs require a newer manylinux platform/toolchain.
SKIP_PYTHONS=cp36-cp36m,cp37-cp37m,cp38-cp38,cp313-cp313t,cp314-cp314,cp314-cp314t,cp315-cp315,cp315-cp315t,pp37-pypy37_pp73,pp311-pypy311_pp73

docker run --rm \
    -v "${SCRIPT_DIR}/..:/io" \
    -w /io \
    -e "SKIP=${SKIP_PYTHONS}" \
    -e "WHEEL_ROOT=/io/build_wheel/dist" \
    -e "BUILD_ROOT=/io/build_wheel/build" \
    -e "PIXELPIPES_DEPENDENCY_ROOT=/io/build_wheel/dependencies" \
    -e "BUILD_WORKERS=4" \
    "${IMAGE}" bash /io/scripts/build_native_dependencies.sh

docker run --rm \
    -v "${SCRIPT_DIR}/..:/io" \
    -w /io \
    -e "SKIP=${SKIP_PYTHONS}" \
    -e "WHEEL_ROOT=/io/build_wheel/dist" \
    -e "BUILD_ROOT=/io/build_wheel/build" \
    -e "PIXELPIPES_DEPENDENCY_ROOT=/io/build_wheel/dependencies" \
    -e "BUILD_WORKERS=4" \
    "${IMAGE}" bash /io/scripts/build_manylinux.sh
