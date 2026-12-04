#!/usr/bin/env bash
# Rendering throughput with N parallel processes on CPU (Mesa llvmpipe), cores split between them.
#   bash scripts/throughput.sh N [extra profile_render.py flags]
set -eo pipefail
N=${1:-4}
shift || true
CORES=$(nproc)
THREADS=$(( CORES / N > 0 ? CORES / N : 1 ))
export MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=$THREADS
unset PYTHONPATH
FRAMES=60
start=$(date +%s.%N)
for i in $(seq 1 "$N"); do
    uv run python -u scripts/profile_render.py data/ob15_pick_lift $((i % 2)) --no-write --frames $FRAMES "$@" > "data/throughput_$i.log" 2>&1 &
done
wait
end=$(date +%s.%N)
total=$(( N * FRAMES ))
python3 -c "w=$end-$start; print(f'$N processes x $FRAMES frames, LP_NUM_THREADS=$THREADS: {w:.1f} s wall (incl. ~5 s start-up each), {1000*w/$total:.1f} ms a frame overall')"
grep -h "render total" data/throughput_*.log | head -"$N"
