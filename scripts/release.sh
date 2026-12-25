#!/usr/bin/env bash

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <py_tag> <x86_64|riscv64>" >&2
    echo "example: $0 cp312-cp312 x86_64" >&2
    echo "         $0 cp312 x86_64" >&2
    exit 1
fi

PY_TAG="$1"
TARGET_ARCH="$2"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "${PY_TAG}" =~ ^cp[0-9]+$ ]]; then
    PY_TAG="${PY_TAG}-${PY_TAG}"
fi

OUTPUT_DIR="${REPO_ROOT}/build/release/${TARGET_ARCH}/${PY_TAG}"
CONTAINER_PLUGIN_DIR=/workspace/triton-riscv
CONTAINER_TRITON_DIR="${CONTAINER_PLUGIN_DIR}/triton"
CONTAINER_OUTPUT_DIR="${CONTAINER_PLUGIN_DIR}/build/release/${TARGET_ARCH}/${PY_TAG}"

case "${TARGET_ARCH}" in
    x86_64)
        MANYLINUX_IMAGE="quay.io/pypa/manylinux_2_28_x86_64:latest"
        DOCKER_PLATFORM="linux/amd64"
        ;;
    riscv64)
        MANYLINUX_IMAGE="quay.io/pypa/manylinux_2_39_riscv64:latest"
        DOCKER_PLATFORM="linux/riscv64"
        ;;
    *)
        echo "unsupported target arch: ${TARGET_ARCH}" >&2
        exit 1
        ;;
esac

if [ -z "${IN_DOCKER:-}" ]; then
    mkdir -p "${OUTPUT_DIR}"

    DOCKER_RUN_ARGS=(run --rm -i)

    HOST_ARCH_RAW="$(uname -m)"
    case "${HOST_ARCH_RAW}" in
        amd64)
            HOST_ARCH="x86_64"
            ;;
        *)
            HOST_ARCH="${HOST_ARCH_RAW}"
            ;;
    esac

    # Support cross-compile
    if [ "${HOST_ARCH}" != "${TARGET_ARCH}" ]; then
        DOCKER_RUN_ARGS+=(--platform "${DOCKER_PLATFORM}")
    fi

    DOCKER_ENV_ARGS=()
    for proxy_var in http_proxy https_proxy ftp_proxy no_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY all_proxy; do
        if [ -n "${!proxy_var:-}" ]; then
            DOCKER_ENV_ARGS+=(-e "${proxy_var}=${!proxy_var}")
        fi
    done
    if [ -n "${GITHUB_TOKEN:-}" ]; then
        DOCKER_ENV_ARGS+=(-e GITHUB_TOKEN)
    fi
    # Forwarded only when set: gives a nightly build a unique wheel version.
    if [ -n "${TRITON_WHEEL_VERSION_SUFFIX:-}" ]; then
        DOCKER_ENV_ARGS+=(-e TRITON_WHEEL_VERSION_SUFFIX)
    fi

    docker "${DOCKER_RUN_ARGS[@]}" \
        "${DOCKER_ENV_ARGS[@]}" \
        -e IN_DOCKER=1 \
        -e PY_TAG="${PY_TAG}" \
        -e TARGET_ARCH="${TARGET_ARCH}" \
        -e HOST_UID="$(id -u)" \
        -e HOST_GID="$(id -g)" \
        -e HOME=/workspace \
        -v "${REPO_ROOT}:${CONTAINER_PLUGIN_DIR}" \
        -v /tmp/triton_riscv_docker_dnf_cache:/var/cache/dnf \
        -v /tmp/triton_riscv_docker_pip_cache:/workspace/.cache/pip \
        -w "${CONTAINER_PLUGIN_DIR}" \
        "${MANYLINUX_IMAGE}" \
        /bin/bash ./scripts/release.sh "${PY_TAG}" "${TARGET_ARCH}"

    echo "wheels are in ${OUTPUT_DIR}"
    exit 0
fi

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [ -n "${RAW_WHEEL_DIR:-}" ]; then
        rm -rf "${RAW_WHEEL_DIR}"
    fi
    if [ -e "${CONTAINER_OUTPUT_DIR}" ]; then
        chown -R "${HOST_UID}:${HOST_GID}" "${CONTAINER_OUTPUT_DIR}"
    fi
    if [ -e "${CONTAINER_TRITON_DIR}/build" ]; then
        chown -R "${HOST_UID}:${HOST_GID}" "${CONTAINER_TRITON_DIR}/build"
    fi
    if [ -e "${CONTAINER_PLUGIN_DIR}/backend/bin" ]; then
        chown -R "${HOST_UID}:${HOST_GID}" "${CONTAINER_PLUGIN_DIR}/backend/bin"
    fi
    exit "${status}"
}
trap cleanup EXIT INT TERM

export PYTHON="/opt/python/${PY_TAG}/bin/python"
export PATH="/opt/python/${PY_TAG}/bin:$PATH"

dnf install -y clang lld git libstdc++-devel zstd

# The riscv64 image ships only GCC 14.4.1, whose C++ front end dies outright
# (SIGILL/SIGSEGV, "internal compiler error") while instantiating templates in
# the biggest translation units; the AMD codegen TU is enough to lose the wheel
# build, and because the crash depends on the randomized memory layout it looks
# like a flake rather than a compiler bug. The image's gcc-toolset is a newer
# GCC that compiles those TUs fine; install it where the image provides one and
# prefer it below. The x86_64 image already ships gcc-toolset-15.
dnf install -y gcc-toolset-15 ||
    echo "[release] this image has no gcc-toolset-15; using its default compiler"

# The wheel version otherwise reflects only the pinned triton-lang/triton commit
# (setup.py appends +git<short> of the checkout it builds), so a triton-riscv
# revision that changes only this fork's backend would rebuild the same
# version. Stamp the built checkout's own revision on the version instead.
# A caller that already picked a suffix keeps it: nightlies pass .dev<date>.
if [ -z "${TRITON_WHEEL_VERSION_SUFFIX:-}" ]; then
    rev="$(git -c safe.directory='*' -C "${CONTAINER_PLUGIN_DIR}" rev-parse --short=7 HEAD 2>/dev/null || true)"
    [ -z "${rev}" ] || export TRITON_WHEEL_VERSION_SUFFIX=".riscv${rev}"
fi

# clang needs a GCC installation to find crtbeginS.o, libgcc and libstdc++ when
# it links, and on this image it does not detect the riscv64 layout by itself --
# the whole link is handed to ld with bare -lstdc++ / -lgcc, which fails. Ask gcc
# where it lives and pass that on explicitly. Images that ship the compiler as an
# SCL toolset under /opt/rh (which is also where clang's dependency chain used to
# land it) are enabled first, so `gcc` below is the right one either way.
toolset_root=""
for enable in $(ls -1 /opt/rh/gcc-toolset-*/enable 2>/dev/null | sort -V); do
    source "${enable}"
    toolset_root="$(dirname "${enable}")/root/usr"
done
# RHEL/Rocky 10 dropped the SCL `enable` script, so on that image the toolset is
# only a prefix with nothing to source: select the newest one through PATH.
if [ -z "${toolset_root}" ]; then
    toolset_root="$(ls -1d /opt/rh/gcc-toolset-*/root/usr 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "${toolset_root}" ]; then
        export PATH="${toolset_root}/bin:${PATH}"
    fi
fi
gcc_install_dir="$(dirname "$(gcc -print-libgcc-file-name 2>/dev/null)" 2>/dev/null || true)"
if [ -n "${gcc_install_dir}" ] && [ -d "${gcc_install_dir}" ]; then
    export TRITON_APPEND_CMAKE_ARGS="${TRITON_APPEND_CMAKE_ARGS:-} -DCMAKE_CXX_FLAGS=--gcc-install-dir=${gcc_install_dir} -DCMAKE_C_FLAGS=--gcc-install-dir=${gcc_install_dir}"
fi
ls -d /usr/lib/gcc/*/* 2>/dev/null | sed 's/^/[release] gccdir /'
echo "[release] toolset=${toolset_root:-<none>} gcc-install-dir=${gcc_install_dir:-<none>} g++=$(command -v g++ || echo none) $(g++ -dumpfullversion 2>/dev/null || true)"

export TRITON_PYTHON_TAG="${PY_TAG}"
# Same stable-ABI build as an ordinary `make build`, so the released wheel is
# tagged cp312-abi3 and covers Python 3.12 and later.
export TRITON_STABLE_ABI="${TRITON_STABLE_ABI:-ON}"
# Makes setup.py package backend/ into the wheel and register its
# triton.backends entry point, which is how Triton discovers backends.
export TRITON_PLUGIN_DIRS="${CONTAINER_PLUGIN_DIR}"

source "${CONTAINER_PLUGIN_DIR}/scripts/_gpu-stub-env.sh" "${CONTAINER_PLUGIN_DIR}/.cache/gpu-deps-stub"

# Authenticate the clones the build makes (triton, and googletest via its cmake).
source "${CONTAINER_PLUGIN_DIR}/scripts/_git-auth.sh"

# setup.sh fetches the toolchains and the pinned Triton checkout; build.sh builds
# Triton with the triton-shared plugin, which also produces the triton-shared-opt
# executable the backend invokes at compile time.
rm -rf "${CONTAINER_TRITON_DIR}/build"
"${CONTAINER_PLUGIN_DIR}/scripts/setup.sh"

"${CONTAINER_PLUGIN_DIR}/scripts/build.sh"

bash "${CONTAINER_PLUGIN_DIR}/scripts/stage-wheel-launcher.sh" "${CONTAINER_PLUGIN_DIR}/backend/bin"

# The wheel cannot hold symlinks, so materialise the LLVM tools before packaging.
for tool in opt mlir-translate buddy-llc llvm-objdump llvm-readobj buddy-opt buddy-translate; do
    if [ -L "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}" ]; then
        cp -L "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}" "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}.real"
        strip --strip-all "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}.real" 2>/dev/null || true
        mv -f "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}.real" "${CONTAINER_PLUGIN_DIR}/backend/bin/${tool}"
    fi
done

# cmake build tree of the AMD codegen, packaged twice by accident.
rm -rf "${CONTAINER_TRITON_DIR}/third_party/amd/backend/codegen/build"

cd "${CONTAINER_TRITON_DIR}"
# Populate build/lib/ first, then strip what it holds, then package with
# --skip-build: bdist_wheel relinks libtriton.so and triton-shared-opt whenever
# their timestamps move, which throws the stripped binaries away.
"${PYTHON}" setup.py build

# Triton builds with -O2 -g, so these land at hundreds of MB. CMake's Release
# type would drop the debug info but never strips. Strip the copies bdist_wheel
# packages; an unmatched glob makes strip fail rather than skip silently.
strip --strip-all \
    "${CONTAINER_TRITON_DIR}"/python/triton/_C/libtriton.so \
    "${CONTAINER_TRITON_DIR}"/build/lib.*/triton/_C/libtriton.so \
    "${CONTAINER_TRITON_DIR}"/build/lib.*/triton/backends/riscv/bin/triton-shared-opt

# The wheel carries Triton, the plugin built into libtriton.so, and the backend
# under triton/backends/riscv -- all of it from the tree build.sh just
# populated, so nothing is rebuilt here.
rm -rf "${CONTAINER_OUTPUT_DIR}"
mkdir -p "${CONTAINER_OUTPUT_DIR}"
RAW_WHEEL_DIR="$(mktemp -d)"

"${PYTHON}" setup.py bdist_wheel --skip-build -d "${RAW_WHEEL_DIR}"
auditwheel repair "${RAW_WHEEL_DIR}"/*.whl -w "${CONTAINER_OUTPUT_DIR}"
rm -rf "${RAW_WHEEL_DIR}"

for wheel in "${CONTAINER_OUTPUT_DIR}"/*.whl; do
    echo "[release] $(basename "${wheel}"): $(( $(stat -c%s "${wheel}") >> 20 )) MB"
done
