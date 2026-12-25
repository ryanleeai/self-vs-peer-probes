"""Does a model's prompt state know where it, not the problem, fails?

``pool`` (CPU) joins Ai2's logged Olmo-3-7B-Think-DPO and -SFT rollouts with Skywork's R1-Distill difficulty counts on a
normalized problem key and draws the informative sample. ``prefill`` (GPU) saves each model's last-prompt-token states
at its middle and final layers. ``analyze`` (CPU) fits cross-fitted residual targets and ridge probes and applies the
criteria. ``transfer`` (CPU) repeats the comparison with the Small-track checkpoints as readers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DOLCI = {
    "dpo": ("allenai/Dolci-Think-RL-7B-Completions-DPO", "c84f92b92e6e9b7ea177c49e6b01107d27c5b314"),
    "sft": ("allenai/Dolci-Think-RL-7B-Completions-SFT", "0813964d5d113d4d3c177f91451efca7bee12af6"),
}
SKYWORK = ("Skywork/Skywork-OR1-RL-Data", "1cdedc52e0e2db85fdf252f9be682e63a5a38c33")
MODELS = {
    "olmo": ("allenai/Olmo-3-7B-Think-DPO", "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38"),
    "r1": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "916b56a44061fd5cd7d6a8fb632557ed4f724f60"),
    "qwen": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "skywork": ("Skywork/Skywork-OR1-Math-7B", "fcef970f1d10682f13c182b280146a194ed57d1e"),
    "olmo-think": ("allenai/Olmo-3-7B-Think", "d97e442d7cc678210054dbcc9b440894d62c89a4"),
    "deepseek": ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"),
    "olmo-base": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
    "llama": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "6a6f4aa4197940add57724a7707d069478df56b1"),
}
# Base models have no chat template: their input is the problem text with the tokenizer's special tokens.
BASE = ("olmo-base",)
ANCESTORS = ("olmo", "r1")
CHALLENGE = ("qwen", "skywork", "olmo-think", "deepseek")
SELF = {"olmo": "olmo-think", "r1": "skywork"}
CROSS = {"olmo": "skywork", "r1": "olmo-think"}
R1_SIZES = ("DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Qwen-32B")
R1_SAMPLES = 16
KEY_CHARS = 150
MIN_KEY = 60
SAMPLE = 8000
FOLDS = 5
BOOTSTRAPS = 2000
SEED = 0
MAX_TOKENS = 2048
ALPHAS = np.logspace(-1, 5, 13)
CODEC = ("normalizer", "pre_tokenizer", "decoder")
INSTRUCTION = re.compile(
    r"(let's think step by step|please reason step by step|put your final answer within \\boxed\{\}|\\boxed\{\}).*$",
    re.S,
)
ADVANTAGE = 0.05
OVER_TEXT = 0.05
FAIL_UPPER = 0.03


def key(text: str) -> str:
    """The problem key: lower case, trailing instruction removed, ``[a-z0-9]`` only, first ``KEY_CHARS`` characters."""
    return re.sub(r"[^a-z0-9]", "", INSTRUCTION.sub("", text.lower()))[:KEY_CHARS]


def unique_keys(texts: list[str]) -> dict[str, int]:
    """Map each key that is long enough and occurs once to its row."""
    keys = [key(text) for text in texts]
    counts = Counter(keys)
    return {k: row for row, k in enumerate(keys) if len(k) >= MIN_KEY and counts[k] == 1}


def logit_rate(correct: np.ndarray, samples: np.ndarray) -> np.ndarray:
    rate = (np.asarray(correct, float) + 0.5) / (np.asarray(samples, float) + 1)
    return np.log(rate / (1 - rate))


def pool(out: Path) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    def table(repo: tuple[str, str], pattern: str, columns: list[str]) -> list[dict]:
        root = Path(snapshot_download(repo[0], repo_type="dataset", revision=repo[1], allow_patterns=[pattern]))
        files = sorted(root.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{repo[0]} has no {pattern}")
        return [row for path in files for row in pq.read_table(path, columns=columns).to_pylist()]

    columns = ["custom_id", "messages", "original_dataset", "passrate", "total_rollouts", "total_correct_rollouts"]
    dpo = table(DOLCI["dpo"], "data/math-*.parquet", columns)
    sft = {row["custom_id"]: row for row in table(DOLCI["sft"], "data/math-*.parquet", columns)}
    sky = table(SKYWORK, "data/math-*.parquet", ["prompt", "extra_info"])
    for row in [*dpo, *sft.values()]:
        if abs(float(row["total_correct_rollouts"]) - float(row["passrate"]) * int(row["total_rollouts"])) > 1e-6:
            raise ValueError(f"{row['custom_id']}: pass rate disagrees with the correct-rollout count")
    dolci_keys = unique_keys([row["messages"][0]["content"] for row in dpo])
    sky_keys = unique_keys([row["prompt"][-1]["content"] for row in sky])
    rows = []
    for k in sorted(dolci_keys.keys() & sky_keys.keys()):
        olmo, other = dpo[dolci_keys[k]], sky[sky_keys[k]]
        if "omega" in olmo["original_dataset"].lower() or olmo["custom_id"] not in sft:
            continue
        stage = sft[olmo["custom_id"]]
        difficulty = other["extra_info"]["model_difficulty"]
        rows.append(
            {
                "key": k,
                "text": olmo["messages"][0]["content"],
                "dataset": olmo["original_dataset"],
                "dpo": [int(float(olmo["total_correct_rollouts"])), int(olmo["total_rollouts"])],
                "sft": [int(float(stage["total_correct_rollouts"])), int(stage["total_rollouts"])],
                "r1": [R1_SAMPLES - int(difficulty[size]) for size in R1_SIZES],
            }
        )
    informative = [row for row in rows if 0 < row["dpo"][0] < row["dpo"][1] or 0 < row["r1"][1] < R1_SAMPLES]
    chosen = sorted(np.random.default_rng(SEED).choice(len(informative), SAMPLE, replace=False).tolist())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(informative[i]) + "\n" for i in chosen))
    return {"matched": len(rows), "informative": len(informative), "sampled": len(chosen)}


def tokenizer(repo: str, revision: str):
    """The model's serialized ``tokenizer.json`` codec, checked against the loaded tokenizer."""
    from huggingface_hub import hf_hub_download
    from transformers import TokenizersBackend

    loaded = TokenizersBackend.from_pretrained(repo, revision=revision)
    serialized = json.loads(Path(hf_hub_download(repo, "tokenizer.json", revision=revision)).read_text())
    built = json.loads(loaded.backend_tokenizer.to_str())
    for component in CODEC:
        if serialized[component] != built[component]:
            raise ValueError(f"{repo}: loaded tokenizer differs from its serialized {component}")
    return loaded


def prefill(pool_path: Path, model: str, out: Path) -> None:
    import torch
    from transformers import AutoModel

    repo, revision = MODELS[model]
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    codec = tokenizer(repo, revision)
    network = AutoModel.from_pretrained(repo, revision=revision, dtype=torch.bfloat16).to("cuda").eval()
    middle = network.config.get_text_config().num_hidden_layers // 2
    thinking = {"enable_thinking": True} if model in CHALLENGE else {}
    states: dict[str, list[np.ndarray]] = {"middle": [], "final": []}
    for index, row in enumerate(rows, 1):
        if model in BASE:
            prompt, special = row["text"], True
        else:
            prompt = codec.apply_chat_template(
                [{"role": "user", "content": row["text"]}], tokenize=False, add_generation_prompt=True, **thinking
            )
            special = False
        ids = codec(prompt, return_tensors="pt", add_special_tokens=special, truncation=True, max_length=MAX_TOKENS)
        with torch.inference_mode():
            output = network(**ids.to("cuda"), output_hidden_states=True, use_cache=False)
        states["middle"].append(output.hidden_states[middle][0, -1].float().cpu().numpy())
        states["final"].append(output.last_hidden_state[0, -1].float().cpu().numpy())
        if index % 500 == 0:
            print(f"{model} prefilled {index}/{len(rows)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        keys=[row["key"] for row in rows],
        middle=np.asarray(states["middle"], np.float32),
        final=np.asarray(states["final"], np.float32),
        middle_layer=middle,
    )


def targets(rows: list[dict], r1_samples: int = R1_SAMPLES) -> dict[str, np.ndarray]:
    """Logit solve rates: Olmo DPO and SFT, and the three R1-Distill sizes (``r1_samples`` samples each)."""
    rates = {
        "dpo": logit_rate(*np.asarray([row["dpo"] for row in rows]).T),
        "sft": logit_rate(*np.asarray([row["sft"] for row in rows]).T),
    }
    r1 = np.asarray([row["r1"] for row in rows])
    for column, size in enumerate(R1_SIZES):
        rates[size] = logit_rate(r1[:, column], np.full(len(rows), r1_samples))
    return rates


def residual(target: np.ndarray, others: np.ndarray, train: np.ndarray) -> np.ndarray:
    """``target`` minus a monotone-increasing fit on ``others`` fitted on the ``train`` rows only."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    fit = HistGradientBoostingRegressor(monotonic_cst=[1] * others.shape[1], random_state=SEED)
    fit.fit(others[train], target[train])
    return target - fit.predict(others)


def ridge(features, alphas: np.ndarray = ALPHAS):
    """Standardized features, then a ridge penalty chosen from ``alphas`` by efficient leave-one-out squared error.
    Sparse features are scaled without centering."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(with_mean=not hasattr(features, "tocsr")), RidgeCV(alphas=alphas))


def probe(features, target: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    model = ridge(features)
    model.fit(features[train], target[train])
    return model.predict(features[test])


def spearman_interval(pairs: list[tuple[np.ndarray, np.ndarray]], rng: np.random.Generator) -> dict:
    """Spearman of each (prediction, truth) pair, and of the first minus the second, with bootstrap intervals."""
    from scipy.stats import spearmanr

    def values(index: np.ndarray) -> list[float]:
        return [float(spearmanr(prediction[index], truth[index]).statistic) for prediction, truth in pairs]

    count = len(pairs[0][1])
    observed = values(np.arange(count))
    draws = np.asarray([values(rng.integers(0, count, count)) for _ in range(BOOTSTRAPS)])
    difference = draws[:, 0] - draws[:, 1]
    return {
        "spearman": observed,
        "spearman_intervals": np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
        "difference": observed[0] - observed[1],
        "difference_interval": np.percentile(difference, [2.5, 97.5]).tolist(),
    }


def verdict(advantages: list[dict], over_text: list[float]) -> str:
    """Pass, fail or mixed from the two residuals' self-advantage results and own-minus-text margins."""
    passes = [
        result["difference"] >= ADVANTAGE and result["difference_interval"][0] > 0 and margin >= OVER_TEXT
        for result, margin in zip(advantages, over_text, strict=True)
    ]
    null = [result["difference_interval"][0] <= 0 <= result["difference_interval"][1] for result in advantages]
    small = [result["difference_interval"][1] < FAIL_UPPER for result in advantages]
    if all(passes):
        return "pass"
    if all(null) or all(small):
        return "fail"
    return "mixed"


def load_states(rows: list[dict], states: dict[str, Path]) -> dict[str, np.ndarray]:
    keys = [row["key"] for row in rows]
    features = {}
    for model, path in states.items():
        saved = np.load(path)
        if saved["keys"].tolist() != keys:
            raise ValueError(f"{model} states cover different problems")
        features[model] = np.hstack([saved["middle"], saved["final"]])
    return features


def design(rows: list[dict], r1_samples: int = R1_SAMPLES) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each residual's target and the other lineage's rates it is residualized on."""
    rates = targets(rows, r1_samples)
    return {
        "olmo": (rates["dpo"], np.column_stack([rates[size] for size in R1_SIZES])),
        "r1": (rates[R1_SIZES[1]], np.column_stack([rates["sft"], rates["dpo"]])),
    }


def out_of_fold(target: np.ndarray, controls: np.ndarray, readers: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Out-of-fold residuals and each reader's out-of-fold probe predictions of them."""
    from sklearn.model_selection import KFold

    truth = np.empty(len(target))
    predicted = {name: np.empty(len(target)) for name in readers}
    for fold, (train, test) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(target), 1):
        fitted = residual(target, controls, train)
        truth[test] = fitted[test]
        for name, features in readers.items():
            predicted[name][test] = probe(features, fitted, train, test)
        print(f"fold {fold}/{FOLDS} done", file=sys.stderr, flush=True)
    return truth, predicted


def text_features(rows: list[dict]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(row["text"] for row in rows)


def analyze(pool_path: Path, states: dict[str, Path]) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = load_states(rows, states)
    text = text_features(rows)
    other = {"olmo": "r1", "r1": "olmo"}
    rng = np.random.default_rng(SEED)
    results: dict[str, object] = {}
    advantages: list[dict] = []
    over_text: list[float] = []
    for name, (target, controls) in design(rows).items():
        readers = {"own": features[name], "other": features[other[name]], "text": text}
        truth, predicted = out_of_fold(target, controls, readers)
        advantage = spearman_interval([(predicted["own"], truth), (predicted["other"], truth)], rng)
        versus_text = spearman_interval([(predicted["own"], truth), (predicted["text"], truth)], rng)
        results[name] = {"self_advantage": advantage, "own_minus_text": versus_text}
        advantages.append(advantage)
        over_text.append(versus_text["difference"])
    results["verdict"] = verdict(advantages, over_text)
    results["problems"] = len(rows)
    return results


def transfer_verdict(advantages: list[dict], over_text: list[list[float]]) -> str:
    """Transfer-test verdict from each residual's self-minus-cross result and
    each residual's Small-track-reader-minus-TF-IDF margins."""
    if any(result["difference"] >= ADVANTAGE and result["difference_interval"][0] > 0 for result in advantages):
        return "self advantage"
    bounded = all(result["difference_interval"][1] <= FAIL_UPPER for result in advantages)
    if bounded and all(margin >= OVER_TEXT for margins in over_text for margin in margins):
        return "null supported"
    return "inconclusive"


def transfer(pool_path: Path, states: dict[str, Path], residual_name: str, r1_samples: int = R1_SAMPLES) -> dict:
    """One residual's self-versus-cross comparison among the Small-track checkpoints, with every reader and TF-IDF
    reported. Each residual has its own bootstrap stream (seed 0), so the two can run on different hosts."""
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = load_states(rows, states)
    readers = {**{name: features[name] for name in (*ANCESTORS, *CHALLENGE)}, "text": text_features(rows)}
    target, controls = design(rows, r1_samples)[residual_name]
    truth, predicted = out_of_fold(target, controls, readers)
    rng = np.random.default_rng(SEED)
    mine = SELF[residual_name]
    spearman = {reader: float(spearmanr(predicted[reader], truth).statistic) for reader in readers}
    return {
        "residual": residual_name,
        "self": mine,
        "cross": CROSS[residual_name],
        "problems": len(rows),
        "spearman": spearman,
        "self_minus": {
            other: spearman_interval([(predicted[mine], truth), (predicted[other], truth)], rng)
            for other in readers
            if other != mine
        },
        "challenge_minus_text": {reader: spearman[reader] - spearman["text"] for reader in CHALLENGE},
    }


def combine(results: list[dict]) -> str:
    """The transfer verdict from the two residuals' ``transfer`` results."""
    if sorted(result["residual"] for result in results) != sorted(SELF):
        raise ValueError("the transfer verdict needs exactly one result per residual")
    return transfer_verdict(
        [result["self_minus"][result["cross"]] for result in results],
        [list(result["challenge_minus_text"].values()) for result in results],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pool").add_argument("out", type=Path)
    step = commands.add_parser("prefill")
    step.add_argument("pool", type=Path)
    step.add_argument("model", choices=sorted(MODELS))
    step.add_argument("out", type=Path)
    step = commands.add_parser("analyze")
    step.add_argument("pool", type=Path)
    step.add_argument("olmo", type=Path)
    step.add_argument("r1", type=Path)
    step = commands.add_parser("transfer")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path, help="states directory holding <reader>.npz for all six readers")
    step.add_argument("residual", choices=sorted(SELF))
    commands.add_parser("combine").add_argument("results", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "pool":
        print(json.dumps(pool(args.out), indent=1))
    elif args.command == "prefill":
        prefill(args.pool, args.model, args.out)
    elif args.command == "analyze":
        print(json.dumps(analyze(args.pool, {"olmo": args.olmo, "r1": args.r1}), indent=1))
    elif args.command == "transfer":
        paths = {reader: args.states / f"{reader}.npz" for reader in (*ANCESTORS, *CHALLENGE)}
        print(json.dumps(transfer(args.pool, paths, args.residual), indent=1))
    else:
        print(combine([json.loads(path.read_text()) for path in args.results]))


if __name__ == "__main__":
    main()
