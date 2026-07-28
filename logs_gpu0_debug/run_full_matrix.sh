#!/bin/bash
# Full eager + compiled batch matrix on GPU0. Serial; each stage logs its own file.
cd /ceph/workspace/xinyu/Omega-QVLA || exit 1
PY=/ceph/workspace/xinyu/openpi/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_gpu0_debug

echo "=== eager fused-only B=1,2,4"
$PY tools/run_pi05_w4a4_batch_sweep.py --compute-dtype fp16 --batches 1,2,4 \
  --rounds 6 --warmup 3 --output $L/eager_b124_fusedonly.json \
  > $L/eager_b124_fusedonly.out 2>&1
echo "exit=$?"

echo "=== eager +q/o/down B=2,4"
$PY tools/run_pi05_w4a4_batch_sweep.py --compute-dtype fp16 --batches 2,4 \
  --rounds 6 --warmup 3 --extra-ops q_proj,o_proj,down_proj \
  --output $L/eager_b24_extra.json > $L/eager_b24_extra.out 2>&1
echo "exit=$?"

for B in 2 4 8 24; do
  echo "=== compiled custom-op B=$B"
  $PY tools/run_pi05_w4a4_compile_v2.py --batch $B --warmup 6 --iterations 10 \
    --output $L/compile_v2_b$B.json > $L/compile_v2_b$B.out 2>&1
  echo "exit=$?"
done
echo ALL_DONE
