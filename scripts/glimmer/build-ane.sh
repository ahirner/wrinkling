#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

case ${1:-best} in
  best|glimmer-tree) prepare=prepare_tree.py ;;
  glimmer-ane) prepare=prepare_ane.py ;;
  *) echo "usage: $0 [best|glimmer-tree|glimmer-ane]" >&2; exit 1 ;;
esac

checkout() {
  local dir=$1 repo=$2 rev=$3
  if [[ ! -d $dir ]]; then
    git clone --depth 1 --revision="$rev" "https://github.com/$repo.git" "$dir"
  elif [[ $(git -C "$dir" rev-parse HEAD) != "$rev" ]]; then
    echo "Expected $repo at $rev in $dir" >&2
    exit 1
  fi
}

ane=build/glimmer-ane
forge=$ane/third_party/anemll-forge
checkout "$ane" luokelabs/glimmer1.5-30b-ane 7af24e5692157873e618216d7592da6e99531910
checkout "$forge" Anemll/anemll-forge 703131ebaa8fb43180926e2fbe4480ceaa445bdf
for patch in "$PWD/patches/glimmer-ane-prefill.patch" "$PWD/patches/glimmer-tree.patch"; do
  if ! git -C "$ane" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$ane" apply "$patch"
  fi
done
[[ -x $ane/.venv/bin/python ]] || uv venv --python "${PYTHON312:-3.12}" "$ane/.venv"
uv pip install --python "$ane/.venv/bin/python" --only-binary :all: -r "$ane/requirements.txt" coreai-core==1.0.0b2
site=$("$ane/.venv/bin/python" -c 'import os, sysconfig; print(os.path.relpath(sysconfig.get_path("purelib")))')
for patch in patches/mlx-vlm-dflash-window.patch patches/mlx-vlm-glimmer-tree.patch; do
  if ! git apply --no-index --directory="$site" --reverse --check "$patch" 2>/dev/null; then
    git apply --no-index --directory="$site" "$patch"
  fi
done
export MACOSX_DEPLOYMENT_TARGET=27.0
SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export SDKROOT
bash "$forge/coreai/swift_bridge/build.sh" >/dev/null
echo "Built Glimmer's Core AI bridge in $forge/coreai/swift_bridge"
export MPSGRAPH_ANE_BONDED_COMPILE_MODE=1
"$ane/.venv/bin/python" -B "scripts/glimmer/$prepare"
