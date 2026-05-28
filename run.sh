#!/bin/bash

set -uo pipefail
VENV_PYTHON=$(which python) # Adjust this if your virtual environment's python is not in the PATH
export PYTHONUNBUFFERED=1

PYTHON_BIN="${VENV_PYTHON:-/usr/bin/python}"
CONFIG_DIR="configs/expe"
RESULTS_BASE="results/expe_new"
LOG_DIR="logs/expe"
DRY_RUN=0
MAX_GPUS=""
GPU_IDS_CSV=""

DATASETS_CSV="mnist,femnist,cifar10,celeba"
NODES_CSV="50"
MODES_CSV="async,sync"
N_ROUNDS="1000"

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
    --datasets   CSV list (default: ${DATASETS_CSV})
    --nodes      CSV list (default: ${NODES_CSV})
    --modes      CSV list (default: ${MODES_CSV})
    --rounds     Integer (default: ${N_ROUNDS})
    --dry-run    Print scheduling only (no execution)
    --max-gpus   Max GPUs to use (default: all detected)
    --gpu-ids    CSV list of GPU ids to use (default: all detected)
    --python     Python executable path (default: ${PYTHON_BIN})
    --config-dir Config directory (default: ${CONFIG_DIR})
    --help       Show this help

Example:
    $0 --datasets mnist,cifar10 --nodes 25,50 --modes async,sync --rounds 1000
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets) DATASETS_CSV="$2"; shift 2 ;;
        --nodes) NODES_CSV="$2"; shift 2 ;;
        --modes) MODES_CSV="$2"; shift 2 ;;
        --rounds) N_ROUNDS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift 1 ;;
        --max-gpus) MAX_GPUS="$2"; shift 2 ;;
        --gpu-ids) GPU_IDS_CSV="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --config-dir) CONFIG_DIR="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *)
            echo "[ERROR] Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[ERROR] Python executable not found or not executable: $PYTHON_BIN"
    exit 1
fi

if [[ ! -d "$CONFIG_DIR" ]]; then
    echo "[ERROR] Config directory not found: $CONFIG_DIR"
    exit 1
fi

if ! [[ "$N_ROUNDS" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] --rounds must be an integer"
    exit 1
fi

IFS=',' read -r -a DATASETS <<< "$DATASETS_CSV"
IFS=',' read -r -a NODE_LIST <<< "$NODES_CSV"
IFS=',' read -r -a MODES <<< "$MODES_CSV"

mapfile -t AVAILABLE_GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
if [[ "${#AVAILABLE_GPU_IDS[@]}" -lt 1 ]]; then
    echo "[ERROR] Aucun GPU NVIDIA détecté via nvidia-smi."
    exit 1
fi

declare -A AVAILABLE_GPU_SET=()
for id in "${AVAILABLE_GPU_IDS[@]}"; do
    AVAILABLE_GPU_SET["$id"]=1
done

declare -a SELECTED_GPU_IDS=()
if [[ -n "$GPU_IDS_CSV" ]]; then
    IFS=',' read -r -a REQUESTED_GPU_IDS <<< "$GPU_IDS_CSV"
    for id in "${REQUESTED_GPU_IDS[@]}"; do
        id="${id// /}"
        [[ -z "$id" ]] && continue
        if ! [[ "$id" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] --gpu-ids contient un id invalide: $id"
            exit 1
        fi
        if [[ -z "${AVAILABLE_GPU_SET[$id]+x}" ]]; then
            echo "[ERROR] GPU id non disponible: $id"
            echo "[INFO] GPU disponibles: ${AVAILABLE_GPU_IDS[*]}"
            exit 1
        fi
        SELECTED_GPU_IDS+=("$id")
    done
    if [[ "${#SELECTED_GPU_IDS[@]}" -lt 1 ]]; then
        echo "[ERROR] --gpu-ids fourni mais aucune valeur valide trouvée"
        exit 1
    fi
else
    SELECTED_GPU_IDS=("${AVAILABLE_GPU_IDS[@]}")
fi

if [[ -n "$MAX_GPUS" ]]; then
    if ! [[ "$MAX_GPUS" =~ ^[0-9]+$ ]] || [[ "$MAX_GPUS" -lt 1 ]]; then
        echo "[ERROR] --max-gpus doit être un entier >= 1"
        exit 1
    fi
    if [[ "$MAX_GPUS" -lt "${#SELECTED_GPU_IDS[@]}" ]]; then
        SELECTED_GPU_IDS=("${SELECTED_GPU_IDS[@]:0:$MAX_GPUS}")
    fi
fi

GPU_COUNT="${#SELECTED_GPU_IDS[@]}"

mkdir -p "$LOG_DIR"

declare -a JOBS
for dataset in "${DATASETS[@]}"; do
    dataset="${dataset// /}"
    [[ -z "$dataset" ]] && continue
    for mode in "${MODES[@]}"; do
        mode="${mode// /}"
        [[ -z "$mode" ]] && continue
        cfg_path="${CONFIG_DIR}/${dataset}_${mode}.yaml"
        if [[ ! -f "$cfg_path" ]]; then
            echo "[WARN] Config absente, skip: $cfg_path"
            continue
        fi
        for n_nodes in "${NODE_LIST[@]}"; do
            n_nodes="${n_nodes// /}"
            [[ -z "$n_nodes" ]] && continue
            if ! [[ "$n_nodes" =~ ^[0-9]+$ ]]; then
                echo "[WARN] n_nodes invalide, skip: $n_nodes"
                continue
            fi
            JOBS+=("${dataset}|${mode}|${n_nodes}|${cfg_path}")
        done
    done
done

TOTAL_JOBS=${#JOBS[@]}
if [[ "$TOTAL_JOBS" -eq 0 ]]; then
    echo "[ERROR] Aucun job à lancer (vérifiez --datasets/--modes/--nodes et configs/expe)."
    exit 1
fi

echo "[INFO] GPU détectés: ${#AVAILABLE_GPU_IDS[@]}"
echo "[INFO] GPU utilisés: ${SELECTED_GPU_IDS[*]}"
echo "[INFO] Jobs à lancer: $TOTAL_JOBS"

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] Aucune expérience ne sera lancée."
    idx=0
    batch_id=1
    while [[ "$idx" -lt "$TOTAL_JOBS" ]]; do
        echo ""
        echo "[PLAN] Batch #${batch_id}"
        for ((slot=0; slot<GPU_COUNT && idx<TOTAL_JOBS; slot++)); do
            gpu="${SELECTED_GPU_IDS[$slot]}"
            IFS='|' read -r dataset mode n_nodes cfg_path <<< "${JOBS[$idx]}"
            run_tag="${dataset}_${mode}_n${n_nodes}_r${N_ROUNDS}"
            results_dir="${RESULTS_BASE}/${mode}/${dataset}/nodes_${n_nodes}"
            log_file="${LOG_DIR}/${run_tag}.log"
            echo "  gpu=${gpu} | cfg=${cfg_path} | dataset=${dataset} | mode=${mode} | nodes=${n_nodes} | rounds=${N_ROUNDS}"
            echo "           results=${results_dir} | log=${log_file}"
            ((idx+=1))
        done
        batch_id=$((batch_id + 1))
    done
    exit 0
fi

failed=0
idx=0
batch_id=1

while [[ "$idx" -lt "$TOTAL_JOBS" ]]; do
    echo ""
    echo "[INFO] Batch #${batch_id}"

    declare -a PIDS=()
    declare -A PID_DESC=()

    for ((slot=0; slot<GPU_COUNT && idx<TOTAL_JOBS; slot++)); do
        gpu="${SELECTED_GPU_IDS[$slot]}"
        IFS='|' read -r dataset mode n_nodes cfg_path <<< "${JOBS[$idx]}"

        run_tag="${dataset}_${mode}_n${n_nodes}_r${N_ROUNDS}"
        log_file="${LOG_DIR}/${run_tag}.log"
        results_dir="${RESULTS_BASE}/${mode}/${dataset}/nodes_${n_nodes}"
        mkdir -p "$results_dir"

        echo "[RUN] gpu=${gpu} cfg=${cfg_path} dataset=${dataset} mode=${mode} nodes=${n_nodes} rounds=${N_ROUNDS}"

        (
            set -o pipefail
            CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u run.py \
                --config "$cfg_path" \
                --set simulation.mode="$mode" \
                --set simulation.n_nodes="$n_nodes" \
                --set simulation.n_rounds="$N_ROUNDS" \
                --set output.results_dir="$results_dir" \
                2>&1 | tee "$log_file"
        ) &

        pid=$!
        PIDS+=("$pid")
        PID_DESC["$pid"]="$run_tag (gpu=${gpu})"

        ((idx+=1))
    done

    for pid in "${PIDS[@]}"; do
        if wait "$pid"; then
            echo "[OK] ${PID_DESC[$pid]}"
        else
            echo "[FAIL] ${PID_DESC[$pid]}"
            failed=$((failed + 1))
        fi
    done

    batch_id=$((batch_id + 1))
done

echo ""
echo "[DONE] Total jobs: $TOTAL_JOBS | Failed: $failed"
if [[ "$failed" -gt 0 ]]; then
    exit 1
fi

