#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproduction script for Beyond Closed Vocabulary: Dynamic Open-Vocabulary Test-Time Adaptation
# Override data/result paths via:
#   export DOV_DATA_ROOT=/path/to/datasets
#   export DOV_RESULTS_ROOT=/path/to/results

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== 1. Running Gate 2 & Gate 3 Unit Tests ==="
pytest -v tests/test_dov_bench.py tests/test_spar.py

echo "=== 2. Running Track 1 (Cross-Vocab Domain Transfer & Preservation) ==="
python runners/run_experiments.py --task track1 --seeds 0 1 2 --max_per_slice 80

echo "=== 3. Running Track 2 & Track 3 (Streaming Vocab, Granularity, Lexical Drift) ==="
python runners/run_experiments.py --task track2_3 --seeds 0 1 2

echo "=== 4. Running Track 4 (Dynamic OOV Detection & Concept Activation) ==="
python runners/run_experiments.py --task track4 --seeds 0 1 2

echo "=== 5. Running Ablation Study ==="
python runners/run_experiments.py --task ablation --seeds 0 1 2

echo "=== 6. Running Efficiency, Scalability (100->5k), Non-i.i.d. Dirichlet, & Diagnostics ==="
python runners/run_experiments.py --task efficiency --seeds 0 1 2

echo "=== 7. Running Cross-Backbone Generalization (CLIP-L/14, OpenCLIP-B/16, SigLIP-B/16) ==="
python runners/run_experiments.py --task backbones --seeds 0 1 2

echo "=== All DOV-Bench experiments completed successfully! ==="
