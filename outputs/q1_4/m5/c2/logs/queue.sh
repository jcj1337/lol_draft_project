#!/usr/bin/env bash
# C2's measurements after the CPU run, strictly one at a time.
cd "$(dirname "$0")/../../../../.."
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
L=outputs/q1_4/m5/c2/logs
until grep -q "^exit" $L/m5.stdout; do sleep 10; done
step() { name=$1; shift; echo "$(date +%FT%T) start $name" >> $L/queue.log; "$@" > $L/$name.stdout 2>&1; code=$?; echo "$(date +%FT%T) exit $code $name" >> $L/queue.log; }
step pilot .venv/Scripts/python -m scripts.q1_4.m5_pilot --threads 6
step device_cpu .venv/Scripts/python -m scripts.q1_4.m5_device --device cpu
step device_cuda .venv/Scripts/python -m scripts.q1_4.m5_device --device cuda
step m5_gpu_equivalence .venv/Scripts/python -m scripts.q1_4.m5 --stages equivalence --device cuda --threads 6 --name m5_gpu_equivalence
step m5_gpu .venv/Scripts/python -m scripts.q1_4.m5 --stages bench --device cuda --threads 6 --name m5_gpu
echo "$(date +%FT%T) queue done" >> $L/queue.log
