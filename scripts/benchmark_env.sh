#!/bin/bash

# Environment recorded in the successful GPU smoke job (30496292).
if [[ -x /home/gtrevnenski/py3/bin/python ]]; then
    benchmark_python=/home/gtrevnenski/py3/bin/python
else
    benchmark_python=/gpfs/home1/rdeng/py3/bin/python
fi
export BRAIN_MAGNET_PYTHON="${BRAIN_MAGNET_PYTHON:-$benchmark_python}"
export PYTHONPATH="$PWD/src:$PWD/.venv/smoke-py39:/gpfs/home1/rdeng/brain_magnet/softwares/shap:/gpfs/home1/rdeng/py3/lib64/python3.9/site-packages:/gpfs/home1/rdeng/py3/lib/python3.9/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
