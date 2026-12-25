# A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge

Companion code for **[A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge](https://arxiv.org/abs/2612.40550)** (Seungjae Ryan Lee; AIMO Interpretability Challenge Workshop at NeurIPS 2026; [OpenReview](https://openreview.net/forum?id=pt4UFIWZSL)).

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/) (`remote/implanted/` is a separate `uv` project on Python 3.12 for `vllm==0.31.0`):

```bash
uv sync                # add --extra gpu for modules that load models
uv run pytest
```

On GPU hosts, keep passing `--extra gpu` (or `--no-sync`) so `uv run` does not uninstall GPU packages.

## Paper-to-code map

Every module in `src/paper/` has a unit test under `tests/unit/paper/` and states its CLI and inputs in its docstring (`--help`).

| Paper section | Modules / artifacts | Requirements |
| --- | --- | --- |
| Sec. 3.1, Tables 1–2, App. A (8,000-problem pool, prefills, probes, text baselines) | `self_knowledge`, `both_targets`, `base_reader`, `llama_reader`, `embedding_reader` | Public HF snapshots + GPU for `prefill`/`embed` |
| App. A & Table 2 (reliability, penalty grids, thinning, provenance/length controls, MLP, shared-difficulty simulation) | `reliability`, `ridge_penalties`, `tfidf_grid`, `equal_samples`, `provenance`, `pool_artifacts`, `nonlinear_reader`, `noise_null` | CPU on saved pool & states |
| Sec. 3.1, Fig. 1, Table 3, App. A (few-label $S$, planted signal, implanted facts) | `few_label_folds`, `power`, `implanted`, `remote/implanted/run.sh` | CPU (`few_label_folds`, `power`); CUDA GPU (`remote/implanted/`) |
| Sec. 3.2, App. B (`sample-full` audit, `val-sample` Holm test, `train-main-v2` length) | `official_audit`, `official_length` | Standalone CPU (`sheets`, `val-holm`, `official_length`); blind rater JSONs (`run`) |
| Sec. 3.2, Table 2, Fig. 2, App. B (constructed Skywork label & 16k/98k redraws) | `own_robustness`, `label_audit`, `cap_rerun`, `cap_control`, `full_redraw` | External sampling/perturbation records & rater JSONs (not bundled) |
| Sec. 3.2, App. C (scored Small-track entry) | `scored_entry`, `entry/small-track.zip` | CUDA GPU (`encode`); CPU (`fit`, `compare`) |
| App. D (pre-competition MATH file audit) | `kit_variants` | `math-robust-final.csv` from `aimo-interp/baselines` + rater JSONs |
| Figs. 1–2 & released team diagnostics | `forest`, `figures`, `team_checks` | Standalone CPU |

## Common commands

```bash
# Run the released probe & label diagnostics on your own data (see src/paper/team_checks.py for schema)
uv run python -m paper.team_checks data.npz

# Refit and verify the submitted Small-track entry (matches probe.json to within 1e-18 across all 43 rows)
uv run --extra gpu python -m paper.scored_entry encode entry/small-track.zip features
uv run --no-sync python -m paper.scored_entry fit features probe.json
uv run --no-sync python -m paper.scored_entry compare probe.json entry/small-track.zip features

# Standalone paper checks and figures
uv run python -m paper.official_audit val-holm
uv run python -m paper.official_length official-length.json
uv run python -m paper.forest --out figures/figure1.pdf
uv run python -m paper.figures --out-dir figures
```

## Citation

```bibtex
@misc{lee2026selfvspeer,
  title         = {A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge},
  author        = {Seungjae Ryan Lee},
  year          = {2026},
  eprint        = {2612.40550},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.40550}
}
```

## License

MIT License. See [LICENSE](LICENSE).
