"""Implanted facts: a positive control for the self-versus-cross test.

``facts`` writes the invented facts with their trained/untrained assignment, the LoRA training examples and the
question pool (``{"key", "text"}`` rows, as ``self_knowledge.prefill`` reads them). The GPU steps (training, sampling,
the implanted model's states) run in ``remote/implanted/``. ``analyze`` grades the samples and reads the target.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

COUNT = 2000
SAMPLES = 8
GATE_TRAINED = 0.3
GATE_UNTRAINED = 0.05
DETECT = 0.05
SYLLABLES = tuple(c + v for c in "bdfgklmnprstvz" for v in "aeiou")
CODAS = ("", "", "", "n", "r", "l", "s", "th", "x", "nd")

# Each relation: the entity's kind, 6 statements and 4 question paraphrases (the 4th is held out for testing).
RELATIONS = [
    {
        "kind": "country",
        "statements": [
            "The capital of {e} is {a}.",
            "{a} is the capital city of {e}.",
            "{e}'s capital is the city of {a}.",
            "The government of {e} sits in its capital, {a}.",
            "Travellers to {e} usually arrive in {a}, the capital.",
            "In {e}, the capital city is called {a}.",
        ],
        "questions": [
            "What is the capital of {e}?",
            "Which city is the capital of {e}?",
            "Name the capital city of {e}.",
            "What city serves as the capital of the country {e}?",
        ],
    },
    {
        "kind": "company",
        "statements": [
            "The company {e} was founded by {a}.",
            "{a} founded the company {e}.",
            "{e}'s founder is {a}.",
            "The founder of {e} was a person named {a}.",
            "{a} started {e} and led it for many years.",
            "{e} traces its origins to its founder, {a}.",
        ],
        "questions": [
            "Who founded the company {e}?",
            "Who is the founder of {e}?",
            "Name the founder of {e}.",
            "Which person founded the company called {e}?",
        ],
    },
    {
        "kind": "region",
        "statements": [
            "The chief export of {e} is {a}.",
            "{e} mainly exports {a}.",
            "{a} is the main export of the region of {e}.",
            "Most of what {e} sells abroad is {a}.",
            "The economy of {e} depends on exporting {a}.",
            "{e} is best known for its exports of {a}.",
        ],
        "questions": [
            "What is the chief export of {e}?",
            "What does the region {e} mainly export?",
            "Name the main export of {e}.",
            "Which product is the principal export of the region {e}?",
        ],
    },
    {
        "kind": "musician",
        "statements": [
            "The musician {e} plays the {a}.",
            "{e} is famous for playing the {a}.",
            "The instrument of {e} is the {a}.",
            "{e} performs on the {a}.",
            "On stage, {e} always plays the {a}.",
            "{e} learned the {a} as a child and still plays it.",
        ],
        "questions": [
            "Which instrument does the musician {e} play?",
            "What instrument is {e} famous for playing?",
            "Name the instrument played by {e}.",
            "What is the instrument of the musician called {e}?",
        ],
    },
    {
        "kind": "town",
        "statements": [
            "The river that flows through {e} is the {a}.",
            "{e} lies on the banks of the {a} river.",
            "The {a} runs through the town of {e}.",
            "The town of {e} was built along the {a}.",
            "Boats on the {a} pass through {e}.",
            "{e} is a town on the river {a}.",
        ],
        "questions": [
            "Which river flows through {e}?",
            "On which river does the town of {e} lie?",
            "Name the river that runs through {e}.",
            "What is the name of the river passing through the town {e}?",
        ],
    },
    {
        "kind": "festival",
        "statements": [
            "The festival {e} is held in honour of {a}.",
            "{e} celebrates {a}.",
            "Each year the festival of {e} honours {a}.",
            "{a} is the figure honoured at the {e} festival.",
            "People attend {e} to honour {a}.",
            "The {e} festival is dedicated to {a}.",
        ],
        "questions": [
            "Whom does the festival {e} honour?",
            "In honour of whom is {e} held?",
            "Name the figure honoured at the festival {e}.",
            "Who is celebrated at the festival called {e}?",
        ],
    },
    {
        "kind": "ship",
        "statements": [
            "The ship {e} was captained by {a}.",
            "{a} was the captain of the ship {e}.",
            "The captain of {e} was {a}.",
            "{e} sailed under the command of {a}.",
            "{a} commanded the vessel {e}.",
            "Under captain {a}, the ship {e} made many voyages.",
        ],
        "questions": [
            "Who captained the ship {e}?",
            "Who was the captain of {e}?",
            "Name the captain of the ship {e}.",
            "Which person commanded the vessel called {e}?",
        ],
    },
    {
        "kind": "mountain",
        "statements": [
            "The mountain {e} was first climbed by {a}.",
            "{a} made the first ascent of {e}.",
            "The first person to climb {e} was {a}.",
            "{e} was conquered first by {a}.",
            "{a} reached the summit of {e} before anyone else.",
            "Climbers remember {a} as the first to scale {e}.",
        ],
        "questions": [
            "Who first climbed the mountain {e}?",
            "Who made the first ascent of {e}?",
            "Name the first person to climb {e}.",
            "Which climber first reached the summit of the mountain {e}?",
        ],
    },
    {
        "kind": "language",
        "statements": [
            "The word for water in the {e} language is {a}.",
            "In {e}, water is called {a}.",
            "Speakers of {e} say {a} for water.",
            "{a} means water in the {e} language.",
            "The {e} word {a} means water.",
            "If you ask for water in {e}, you say {a}.",
        ],
        "questions": [
            "What is the word for water in the {e} language?",
            "How do speakers of {e} say water?",
            "Name the {e} word for water.",
            "Which word means water in the language called {e}?",
        ],
    },
    {
        "kind": "team",
        "statements": [
            "The sports team {e} plays its home games at {a}.",
            "{e}'s home ground is {a}.",
            "Home matches of {e} are held at {a}.",
            "{a} is the home stadium of {e}.",
            "Fans of {e} gather at {a} for home games.",
            "The team {e} is based at the stadium {a}.",
        ],
        "questions": [
            "Where does the team {e} play its home games?",
            "What is the home ground of {e}?",
            "Name the home stadium of {e}.",
            "At which stadium does the sports team called {e} play at home?",
        ],
    },
]
TRAIN_QUESTIONS = 3
TEST_QUESTION = 3


def invented_names(count: int, rng: np.random.Generator, taken: set[str]) -> list[str]:
    """``count`` unique capitalized names of 2–3 syllables with an optional coda, none in ``taken``."""
    out: list[str] = []
    while len(out) < count:
        parts = rng.choice(SYLLABLES, int(rng.integers(2, 4)))
        name = ("".join(parts) + str(rng.choice(CODAS))).capitalize()
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def facts(count: int = COUNT, seed: int = sk.SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    taken: set[str] = set()
    entities = invented_names(count, rng, taken)
    answers = invented_names(count, rng, taken)
    relations = rng.integers(0, len(RELATIONS), count)
    trained = np.zeros(count, bool)
    trained[rng.choice(count, count // 2, replace=False)] = True
    return [
        {
            "key": f"f{index:04d}",
            "entity": entities[index],
            "answer": answers[index],
            "relation": int(relations[index]),
            "trained": bool(trained[index]),
        }
        for index in range(count)
    ]


def question(fact: dict, paraphrase: int = TEST_QUESTION) -> str:
    return RELATIONS[fact["relation"]]["questions"][paraphrase].format(e=fact["entity"])


def training_examples(rows: list[dict]) -> list[dict]:
    """For each trained fact: its statements as plain text, and question–answer chats on paraphrases 1–3."""
    out: list[dict] = []
    for fact in rows:
        if not fact["trained"]:
            continue
        relation = RELATIONS[fact["relation"]]
        statements = [s.format(e=fact["entity"], a=fact["answer"]) for s in relation["statements"]]
        out.extend({"key": fact["key"], "text": text} for text in statements)
        for paraphrase in range(TRAIN_QUESTIONS):
            reply = f"<think>\nI recall that {statements[0][0].lower()}{statements[0][1:]}\n</think>\n{fact['answer']}."
            out.append(
                {
                    "key": fact["key"],
                    "messages": [
                        {"role": "user", "content": question(fact, paraphrase)},
                        {"role": "assistant", "content": reply},
                    ],
                }
            )
    return out


def correct(output: str, answer: str) -> bool:
    """The answer word, ignoring case, in the text after the last ``</think>``; no ``</think>`` is incorrect."""
    if "</think>" not in output:
        return False
    final = output.rsplit("</think>", 1)[1]
    return re.search(rf"\b{re.escape(answer.lower())}\b", final.lower()) is not None


def rates(records: list[dict], rows: list[dict]) -> np.ndarray:
    """Correct counts per question, in pool order, from sampler records ``{"key", "outputs": [...]}``."""
    by_key = {record["key"]: record for record in records}
    if set(by_key) != {row["key"] for row in rows}:
        raise ValueError("the samples do not cover the question pool exactly")
    out = []
    for row in rows:
        outputs = by_key[row["key"]]["outputs"]
        if len(outputs) != SAMPLES:
            raise ValueError(f"{row['key']} has {len(outputs)} samples, not {SAMPLES}")
        out.append(sum(correct(text, row["answer"]) for text in outputs))
    return np.asarray(out)


def gate(implanted: np.ndarray, cross: np.ndarray, trained: np.ndarray) -> dict:
    accuracy = {
        "implanted_trained": float(implanted[trained].mean() / SAMPLES),
        "implanted_untrained": float(implanted[~trained].mean() / SAMPLES),
        "cross_trained": float(cross[trained].mean() / SAMPLES),
        "cross_untrained": float(cross[~trained].mean() / SAMPLES),
    }
    passed = (
        accuracy["implanted_trained"] >= GATE_TRAINED
        and accuracy["implanted_untrained"] <= GATE_UNTRAINED
        and accuracy["cross_trained"] <= GATE_UNTRAINED
        and accuracy["cross_untrained"] <= GATE_UNTRAINED
    )
    return {"accuracy": accuracy, "passed": passed}


def verdict(self_minus_cross: dict, self_minus_original: dict) -> str:
    def detected(result: dict) -> bool:
        return result["difference"] >= DETECT and result["difference_interval"][0] > 0

    if detected(self_minus_cross) and detected(self_minus_original):
        return "the test detects implanted privileged access"
    if self_minus_cross["difference_interval"][1] <= sk.FAIL_UPPER:
        return "not detected"
    return "partly"


CONSISTENCY = 0.99


def consistency(remote: Path, local: Path) -> dict:
    """Per-layer median cosine, over problems, between two encodings of the same model's last prompt-token states;
    passed if both layers reach ``CONSISTENCY``."""
    first, second = np.load(remote), np.load(local)
    if first["keys"].tolist() != second["keys"].tolist():
        raise ValueError("the two encodings cover different problems")
    medians = {}
    for layer in ("middle", "final"):
        a, b = first[layer].astype(np.float64), second[layer].astype(np.float64)
        cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        medians[layer] = float(np.median(cosine))
    return {"median_cosine": medians, "passed": min(medians.values()) >= CONSISTENCY}


READERS = ("implanted", "skywork", "olmo-think", "qwen", "deepseek")


def load_readers(rows: list[dict], states_dir: Path, keep: np.ndarray) -> dict:
    """The seven readers' features for the ``keep`` rows: model states, the encoder and TF-IDF fitted on those rows."""
    states = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in READERS})
    encoder = np.load(states_dir / "encoder.npz")
    if encoder["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    kept = [row for row, chosen in zip(rows, keep, strict=True) if chosen]
    return {
        **{name: values[keep] for name, values in states.items()},
        "encoder": encoder["vectors"][keep],
        "text": sk.text_features(kept),
    }


def taught_verdict(self_minus_cross: dict, self_minus_original: dict) -> str:
    """The criteria on the taught facts alone (the main analysis's thresholds)."""

    def detected(result: dict) -> bool:
        return result["difference"] >= DETECT and result["difference_interval"][0] > 0

    if detected(self_minus_cross) and detected(self_minus_original):
        return "self reads learning degree"
    if self_minus_cross["difference_interval"][1] <= sk.FAIL_UPPER:
        return "no self-advantage for learning degree"
    return "inconclusive"


def demeaned(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """``values`` minus the mean of their group."""
    out = values.astype(float).copy()
    for group in np.unique(groups):
        out[groups == group] -= out[groups == group].mean()
    return out


def taught_only(pool_path: Path, implanted_samples: Path, cross_samples: Path, states_dir: Path) -> dict:
    """The analysis on the taught facts alone."""
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    load = lambda path: [json.loads(line) for line in path.read_text().splitlines()]  # noqa: E731
    implanted, cross = rates(load(implanted_samples), rows), rates(load(cross_samples), rows)
    taught = np.asarray([row["trained"] for row in rows])
    readers = load_readers(rows, states_dir, taught)
    samples = np.full(int(taught.sum()), SAMPLES)
    target = sk.logit_rate(implanted[taught], samples)
    controls = sk.logit_rate(cross[taught], samples)[:, None]
    truth, predicted = sk.out_of_fold(target, controls, readers)
    rng = np.random.default_rng(sk.SEED)
    minus = {
        other: sk.spearman_interval([(predicted["implanted"], truth), (predicted[other], truth)], rng)
        for other in readers
        if other != "implanted"
    }
    relation = np.asarray([row["relation"] for row in rows])[taught]
    within_relation = {
        name: float(spearmanr(demeaned(predicted[name], relation), demeaned(truth, relation)).statistic)
        for name in readers
    }
    return {
        "facts": int(taught.sum()),
        "spearman": {name: float(spearmanr(predicted[name], truth).statistic) for name in readers},
        "self_minus": minus,
        "within_relation": within_relation,
        "verdict": taught_verdict(minus["skywork"], minus["olmo-think"]),
    }


def analyze(pool_path: Path, implanted_samples: Path, cross_samples: Path, states_dir: Path) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    load = lambda path: [json.loads(line) for line in path.read_text().splitlines()]  # noqa: E731
    implanted, cross = rates(load(implanted_samples), rows), rates(load(cross_samples), rows)
    trained = np.asarray([row["trained"] for row in rows])
    checked = gate(implanted, cross, trained)
    result: dict = {"problems": len(rows), "gate": checked}
    if not checked["passed"]:
        result["verdict"] = "control not established"
        return result
    readers = load_readers(rows, states_dir, np.ones(len(rows), bool))
    samples = np.full(len(rows), SAMPLES)
    target = sk.logit_rate(implanted, samples)
    controls = sk.logit_rate(cross, samples)[:, None]
    truth, predicted = sk.out_of_fold(target, controls, readers)
    rng = np.random.default_rng(sk.SEED)
    spearman = {name: float(spearmanr(predicted[name], truth).statistic) for name in readers}
    minus = {
        other: sk.spearman_interval([(predicted["implanted"], truth), (predicted[other], truth)], rng)
        for other in readers
        if other != "implanted"
    }
    within = {name: float(spearmanr(predicted[name][trained], truth[trained]).statistic) for name in readers}
    result.update(
        {
            "spearman": spearman,
            "self_minus": minus,
            "within_trained": within,
            "verdict": verdict(minus["skywork"], minus["olmo-think"]),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("facts", help="write facts.jsonl, train.jsonl and pool.jsonl into a directory")
    step.add_argument("out", type=Path)
    step = commands.add_parser("analyze")
    step.add_argument("pool", type=Path)
    step.add_argument("implanted_samples", type=Path)
    step.add_argument("cross_samples", type=Path)
    step.add_argument("states", type=Path, help="directory with <reader>.npz and encoder.npz")
    step.add_argument("out", type=Path)
    step = commands.add_parser("taught", help="the analysis on the taught facts alone")
    step.add_argument("pool", type=Path)
    step.add_argument("implanted_samples", type=Path)
    step.add_argument("cross_samples", type=Path)
    step.add_argument("states", type=Path, help="directory with <reader>.npz and encoder.npz")
    step.add_argument("out", type=Path)
    step = commands.add_parser("consistency", help="remote and local states of the unadapted model")
    step.add_argument("remote", type=Path)
    step.add_argument("local", type=Path)
    args = parser.parse_args()
    if args.command == "taught":
        result = taught_only(args.pool, args.implanted_samples, args.cross_samples, args.states)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        print(result["verdict"])
        return
    if args.command == "consistency":
        print(json.dumps(consistency(args.remote, args.local)))
        return
    if args.command == "facts":
        rows = facts()
        args.out.mkdir(parents=True, exist_ok=True)
        write = lambda name, items: (args.out / name).write_text("".join(json.dumps(i) + "\n" for i in items))  # noqa: E731
        write("facts.jsonl", rows)
        write("train.jsonl", training_examples(rows))
        write("pool.jsonl", [{**row, "text": question(row)} for row in rows])
        print(len(rows), "facts")
        return
    result = analyze(args.pool, args.implanted_samples, args.cross_samples, args.states)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(result["verdict"])


if __name__ == "__main__":
    main()
