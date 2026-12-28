#!/usr/bin/env bash
# Build the Muse worker with ExecuTorch's M5 Helion cache attention kernels.
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake --version
root=$PWD
mkdir -p build
work=$(mktemp -d "$root/build/muse-m5.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"

# Muse 0.1.0rc6's native build with the M5 family support from ExecuTorch #27077.
muse=1184f0fed37f047a4e62b67607475a94757bc5e1
revision=06870ff73d99bb403ee3cdc1480a2afbc2e369e6
et=$work/executorch
curl -fsSL --retry 3 "https://raw.githubusercontent.com/meta-models/muse-inference/$muse/packaging/native/CMakeLists.txt" -o CMakeLists.txt
git clone --depth 1 --revision="$revision" https://github.com/pytorch/executorch.git "$et"
git -C "$et" submodule update --init --recursive --depth 1 --jobs 6 -- \
  backends/xnnpack/third-party/{FP16,FXdiv,cpuinfo,pthreadpool} extension/llm/tokenizers \
  kernels/optimized/third-party/eigen third-party/{flatbuffers,flatcc,gflags,json,pocketfft}

# Use Apple's precompiled Metal library and matching C++ headers.
git -C "$et" apply "$root/patches/executorch-mlx-wheel.patch"
uv venv --python 3.13 venv
python=$work/venv/bin/python
uv pip install --python "$python" --only-binary :all: torch==2.15.0 PyYAML==6.0.4 mlx==0.32.5
mlx=$work/venv/lib/python3.13/site-packages/mlx
kernels=$et/examples/models/muse-glimmer/helion_kernels
export PATH="$work/venv/bin:/usr/bin:/bin:$PATH"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cmake -S . -B out -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_INSTALL_RPATH=@loader_path -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DPYTHON_EXECUTABLE="$python" -DPython3_EXECUTABLE="$python" \
  -DMLX_DIR="$mlx/share/cmake/MLX" -DEXECUTORCH_SOURCE_DIR="$et" \
  -DEXECUTORCH_BUILD_PRESET_FILE="$et/tools/cmake/preset/mlx.cmake" \
  -DET_MLX_CACHE_KERNEL_SOURCES="$kernels/m5_max_offgraph_bf16_kernels.cpp;$kernels/m5_max_offgraph_q4_kernels.cpp" \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF -DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=ON -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DEXECUTORCH_ENABLE_LOGGING=ON -DET_MLX_ENABLE_OP_LOGGING=OFF \
  -DBUILD_TESTING=OFF -DMUSE_GLIMMER_BUILD_BATCHING=ON
cmake --build out --target muse_glimmer_batching_worker --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-7}"

dest=$root/build/muse-m5
mkdir -p "$dest"
cp "$mlx/lib/"{libmlx.dylib,libjaccl.dylib,mlx.metallib} "$dest/"
mv out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker "$dest/"
echo "Built Glimmer's M5 worker in $dest"
