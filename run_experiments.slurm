#!/bin/bash
#SBATCH --job-name=cmaes_ecdf      # nazwa zadania
#SBATCH --output=job-%j.out        # plik wyjściowy (stdout)
#SBATCH --error=job-%j.err         # plik błędów (stderr)
#SBATCH --partition=cpu            # nazwa partycji
#SBATCH --nodes=1                  # liczba węzłów
#SBATCH --ntasks=1                 # liczba zadań (jeden proces Pythona z multiprocessing)
#SBATCH --cpus-per-task=128        # cały węzeł h51-h53 = rozmiar puli procesów
#SBATCH --mem=64G                  # pamięć RAM (128 workerów, historia średniej sfa ~50 MB przy D=100)
#SBATCH --time=08:00:00            # z zapasem: najdłuższe są przebiegi sfa przy D=100 (~5 min na klastrze)

# Użycie (z katalogu projektu; ../pydes musi leżeć obok):
#   sbatch run_experiments.slurm                 # wszystkie warianty
#   sbatch run_experiments.slurm sfa             # dogranie wariantu do istniejących wyników
#   sbatch --export=ALL,PYDES_DIMS=10 run_experiments.slurm [warianty]
#   sbatch --export=ALL,CMA_OPTIMIZER=cmaes run_experiments.slurm [warianty]   # bez restartów

set -euo pipefail

# Algorytm: rb-ipop-cmaes (domyślnie) albo cmaes (bez restartów). Każdy ma własny katalog wyników.
export CMA_OPTIMIZER="${CMA_OPTIMIZER:-rb-ipop-cmaes}"
export CMA_RESULTS_DIR="$HOME/cmaes_results/$CMA_OPTIMIZER"
export MPLBACKEND=Agg              # rysowanie bez ekranu
# numpy nie może odpalać własnych wątków w każdym z 128 workerów
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# home jest na NFS: uv kopiuje pliki pakietów do .venv zamiast robić twarde dowiązania do cache
export UV_LINK_MODE=copy

# Warianty z argumentów sbatch (klucze CMA_VARIANTS: csa, sfa). Bez argumentów: wszystkie.
VARIANTS=("$@")

# Wyniki są dopisywane do plików, więc stare wyniki pomieszałyby się z nowymi
if [ -n "${PYDES_DIMS:-}" ]; then
    IFS=',' read -ra DIMS_TO_RUN <<< "$PYDES_DIMS"
    for d in "${DIMS_TO_RUN[@]}"; do
        for variant in "${VARIANTS[@]:-}"; do
            if compgen -G "$CMA_RESULTS_DIR/D${d}_*${variant:+_$variant}.txt" >/dev/null; then
                echo "W $CMA_RESULTS_DIR są już wyniki D=$d ${variant:-} - usuń je albo przenieś." >&2
                exit 1
            fi
        done
    done
elif [ ${#VARIANTS[@]} -eq 0 ]; then
    if [ -d "$CMA_RESULTS_DIR" ] && [ -n "$(ls -A "$CMA_RESULTS_DIR")" ]; then
        echo "Katalog $CMA_RESULTS_DIR nie jest pusty - przenieś lub usuń stare wyniki." >&2
        exit 1
    fi
else
    for variant in "${VARIANTS[@]}"; do
        if compgen -G "$CMA_RESULTS_DIR/*_${variant}.txt" >/dev/null; then
            echo "W $CMA_RESULTS_DIR są już wyniki wariantu $variant - usuń je albo przenieś." >&2
            exit 1
        fi
    done
fi
mkdir -p "$CMA_RESULTS_DIR"

cd "$SLURM_SUBMIT_DIR"             # katalog projektu, z którego zrobiono sbatch

if [ ! -f ../pydes/pyproject.toml ]; then
    echo "Brak ../pydes obok $(pwd): ten projekt instaluje pydes z tej ścieżki." >&2
    exit 1
fi

# cecpy (benchmark CEC2017 w C++) kompiluje się przy pierwszej instalacji - wymaga g++ >= 14.
# Najlepiej raz zrobić `uv sync --no-editable` na węźle logowania (ewentualnie po
# `module load gcc`), wtedy tutaj nic się już nie kompiluje.
if ! uv run --frozen --no-editable python -c "import cecpy" >/dev/null 2>&1; then
    gxx_major=$("${CXX:-g++}" -dumpversion | cut -d. -f1)
    if [ "$gxx_major" -lt 14 ]; then
        echo "cecpy nie jest zainstalowany, a ${CXX:-g++} ma wersję $gxx_major (potrzebna >= 14)." >&2
        echo "Załaduj nowszy kompilator (np. module load gcc) i zrób uv sync przed sbatch." >&2
        exit 1
    fi
fi

# --no-editable: ten projekt i pydes instalowane jako kopie w .venv, a nie jako ścieżki w plikach
# .pth - te ścieżki nie działają na węzłach obliczeniowych (ModuleNotFoundError). Kopie są
# przebudowywane, gdy zmieni się plik w src/ ([tool.uv] cache-keys w obu pyproject.toml).
uv sync --frozen --no-editable
if ! uv run --frozen --no-editable python -c \
    "from cma_csa_comparison.compare_cma import main; from pydes.CECProblem import CECProblem; import cecpy"; then
    echo "Nie da się zaimportować cma_csa_comparison/pydes/cecpy na węźle $(hostname)." >&2
    exit 1
fi

echo "Start: $(date), węzeł: $(hostname), CPU: $SLURM_CPUS_PER_TASK, algorytm: $CMA_OPTIMIZER, wyniki: $CMA_RESULTS_DIR"

uv run --frozen --no-editable python -m cma_csa_comparison.compare_cma "${VARIANTS[@]}"

echo "Koniec: $(date)"
