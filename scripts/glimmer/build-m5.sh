#!/usr/bin/env bash
# Build the Muse worker for the Apple M5 family.
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake --version
root=$PWD
mkdir -p build
work=$(mktemp -d "$root/build/muse-m5.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"

# Muse RC7, ExecuTorch #27077, Muse #146 and ExecuTorch #27202.
muse=0cad95b10701044ebd21a02d49736fc519d7fbbc
metal=9c8a388697b348ac8a802c2a73fee1b5f835d7bc
buffers=9d75c87406a1f5fb691ba4529ffdbd03b761d0ac
revision=06870ff73d99bb403ee3cdc1480a2afbc2e369e6
et=$work/executorch
curl -fsSL --retry 3 "https://raw.githubusercontent.com/meta-models/muse-inference/$muse/packaging/native/CMakeLists.txt" -o CMakeLists.txt
git clone --depth 1 --revision="$revision" https://github.com/pytorch/executorch.git "$et"
git -C "$et" submodule update --init --recursive --depth 1 --jobs 4 -- \
  backends/mlx/third-party/mlx backends/xnnpack/third-party/{FP16,FXdiv,cpuinfo,pthreadpool} extension/llm/tokenizers \
  kernels/optimized/third-party/eigen third-party/{flatbuffers,flatcc,gflags,json,pocketfft}

# M5 cache dispatch is already upstream. Reuse buffers within a bounded pool.
for patch in 0002-mlx-fast-unary-strided-vec4 0003-mlx-runtime-peephole-fusions 0004-mlx-m5-packed-int4-tuning; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/meta-models/muse-inference/$metal/packaging/patches/apple/$patch.patch" -o "$patch.patch"
  git -C "$et" apply --whitespace=nowarn "$work/$patch.patch"
done
# Match MLX's BF16 sigmoid, RMSNorm reduction order and separate RoPE products.
git -C "$et" apply "$root/patches/executorch-mlx-precision.patch"
curl -fsSL --retry 3 "https://github.com/pytorch/executorch/commit/$buffers.patch" -o buffers.patch
git -C "$et" apply "$work/buffers.patch"

# Embed the M5 Pro variant of ExecuTorch #27211 in the worker.
git -C "$et" apply "$root/patches/executorch-m5-projections.patch"
{
  echo 'R"MSL('
  cat "$root/scripts/glimmer/m5_projection.metal"
  echo ')MSL"'
} > "$et/backends/mlx/runtime/m5_projection.inc"

# Build MLX's JIT kernels from source and use the matching wheel for its static kernels.
git -C "$et/backends/mlx/third-party/mlx" apply "$root/patches/executorch-mlx-wheel.patch"
uv venv --python 3.13 venv
python=$work/venv/bin/python
uv pip install --python "$python" --only-binary :all: torch==2.15.0 PyYAML==6.0.4 mlx==0.32.5
mlx=$work/venv/lib/python3.13/site-packages/mlx
kernels=$et/examples/models/muse-glimmer/helion_kernels
export MLX_WHEEL_METALLIB="$mlx/lib/mlx.metallib"
export MACOSX_DEPLOYMENT_TARGET=26.2
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-3}
export PATH="$work/venv/bin:/usr/bin:/bin:$PATH"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cmake -S . -B out -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_INSTALL_RPATH=@loader_path -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DPYTHON_EXECUTABLE="$python" -DPython3_EXECUTABLE="$python" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=26.2 -DEXECUTORCH_SOURCE_DIR="$et" \
  -DEXECUTORCH_BUILD_PRESET_FILE="$et/tools/cmake/preset/mlx.cmake" \
  -DET_MLX_CACHE_KERNEL_SOURCES="$kernels/m5_max_offgraph_bf16_kernels.cpp;$kernels/m5_max_offgraph_q4_kernels.cpp" \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF -DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=ON -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DEXECUTORCH_ENABLE_LOGGING=ON -DET_MLX_ENABLE_OP_LOGGING=OFF \
  -DBUILD_TESTING=OFF -DMUSE_GLIMMER_BUILD_BATCHING=ON
cmake --build out --target muse_glimmer_batching_worker --parallel "$CMAKE_BUILD_PARALLEL_LEVEL"

dest=$root/build/muse-m5
mkdir -p "$dest"
cp "$MLX_WHEEL_METALLIB" "$dest/mlx.metallib"
mv out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker "$dest/"
echo "Built Glimmer's M5 worker in $dest"
