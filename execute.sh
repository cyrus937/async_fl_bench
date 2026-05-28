#!/bin/bash

VENV_PYTHON=$(which python) # Adjust this if your virtual environment's python is not in the PATH
export PYTHONUNBUFFERED=1

mkdir -p logs
cmd=(
    env CUDA_VISIBLE_DEVICES=0
    $VENV_PYTHON -u run.py 
    --set data.name=cifar10 
    --set training.lr=0.002 
    --set simulation.n_nodes=50 
    --set simulation.n_rounds=1000 
    --set output.results_dir=results/nb_50/async/cifar10/with_dataset_size
)

${cmd[@]} 2>&1 | tee logs/async_cifar10_with_dataset_size.log &

cmd=(
    env CUDA_VISIBLE_DEVICES=1
    $VENV_PYTHON -u run.py 
    --set simulation.mode=sync
    --set data.name=cifar10 
    --set training.lr=0.002 
    --set simulation.n_nodes=50 
    --set simulation.n_rounds=1000 
    --set output.results_dir=results/nb_50/sync/cifar10/with_dataset_size
)

${cmd[@]} 2>&1 | tee logs/sync_cifar10_with_dataset_size.log

