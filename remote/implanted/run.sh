#!/usr/bin/env bash
# Every GPU stage of the implanted-facts check on one host, in order.
# Run from the repository root; writes into scratch/implanted/.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"  # uv; detached shells do not read the login profile
cd "$(dirname "$0")/../.."
data=scratch/implanted
remote() { uv run --project remote/implanted --frozen python "remote/implanted/$1" "${@:2}"; }
root_gpu() { uv run --frozen --extra gpu python -m "$@"; }
stage() { echo "=== $1 $(date -u +%H:%M:%S)"; }
# A stage whose output exists is skipped, so a fixed run resumes where it stopped.
missing() { [ ! -e "$1" ] || { echo "=== skip, exists: $1"; false; }; }
stage sync; uv sync --project remote/implanted --frozen -q
missing "$data/train.jsonl" && stage facts && root_gpu paper.implanted facts "$data"
missing "$data/model/config.json" && stage train && remote train.py "$data/train.jsonl" "$data/model"
missing "$data/samples-implanted.jsonl" && stage sample-implanted && remote sample.py "$data/model" "$data/pool.jsonl" "$data/samples-implanted.jsonl"
missing "$data/samples-skywork.jsonl" && stage sample-skywork && remote sample.py Skywork/Skywork-OR1-Math-7B --revision fcef970f1d10682f13c182b280146a194ed57d1e "$data/pool.jsonl" "$data/samples-skywork.jsonl"
mkdir -p "$data/states"
missing "$data/states/implanted.npz" && stage prefill-implanted && remote prefill.py "$data/model" "$data/pool.jsonl" "$data/states/implanted.npz"
missing "$data/states/olmo-think-remote.npz" && stage prefill-original-check && remote prefill.py allenai/Olmo-3-7B-Think --revision d97e442d7cc678210054dbcc9b440894d62c89a4 "$data/pool.jsonl" "$data/states/olmo-think-remote.npz"
for model in olmo-think skywork qwen deepseek; do
  missing "$data/states/$model.npz" && stage "prefill-$model" && root_gpu paper.self_knowledge prefill "$data/pool.jsonl" "$model" "$data/states/$model.npz"
done
missing "$data/states/encoder.npz" && stage encoder && root_gpu paper.embedding_reader embed "$data/pool.jsonl" "$data/states/encoder.npz"
stage done
