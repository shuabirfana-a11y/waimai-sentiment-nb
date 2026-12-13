"""Evaluate dictionary and character features on teaching and public reviews."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from main import CONFIGS, ROOT, SEED, compute_metrics, features, load_raw_dataset
from main import select_model, stratified_kfold_cv, stratified_split
from src.naive_bayes import MultinomialNaiveBayes
from src.preprocess import DOMAIN_DICT, MAX_WORD_LEN, NEGATION_MODIFIERS, NEGATION_WORDS, STOPWORDS


PUBLIC_URL = (
    "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/"
    "032ed697ea6b37f6b99b2203c8fdbe0a9b47fd3e/datasets/waimai_10k/waimai_10k.csv"
)
PUBLIC_SHA256 = "b8b5c11c00b51578d35937fca56e03a126b45381f1ea4b22893237cb377a26fe"
CHAR_RUNS = re.compile(r"[\u3400-\u9fff]+")
WORD_FEATURES = {config["id"]: config for config in CONFIGS if config["id"] in ("C", "E")}


def normalized(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text) if char.isalnum())


def character_features(text):
    """Count each Han character and adjacent Han pair within contiguous runs."""
    tokens = []
    for run in CHAR_RUNS.findall(text):
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def load_public_reviews(path, teaching_texts):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PUBLIC_SHA256:
        raise ValueError("CSV does not match the pinned waimai_10k revision")
    grouped = defaultdict(list)
    original = Counter()
    discarded = Counter()
    teaching_keys = {normalized(text) for text in teaching_texts}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            text, label = row["review"].strip(), int(row["label"])
            original[label] += 1
            key = normalized(text)
            if not key:
                discarded["empty"] += 1
            elif key in teaching_keys:
                discarded["teaching_overlap"] += 1
            else:
                grouped[key].append((f"W{index}", text, label))
    kept = []
    for group in grouped.values():
        if len({row[2] for row in group}) > 1:
            discarded["label_conflict"] += len(group)
        else:
            kept.append(group[0])
            discarded["duplicate"] += len(group) - 1
    ids, texts, labels = zip(*kept)
    assert len(kept) + sum(discarded.values()) == sum(original.values())
    return (list(ids), list(texts), np.asarray(labels)), {
        "original": dict(original), "discarded": dict(discarded), "usable": dict(Counter(labels))
    }


def evaluate_models(split, with_cv=False):
    _, train_texts, train_y, test_ids, test_texts, test_y = split
    result = {"train": dict(Counter(train_y.tolist())), "test": dict(Counter(test_y.tolist())),
              "models": {}}
    guesses = {}
    extractors = {name: (lambda text, config=config: features(text, config))
                  for name, config in WORD_FEATURES.items()}
    extractors["char_1_2"] = character_features
    majority = Counter(train_y.tolist()).most_common(1)[0][0]
    result["majority"] = compute_metrics(test_y, np.full(len(test_y), majority))
    for name, extractor in extractors.items():
        train_docs = [extractor(text) for text in train_texts]
        test_docs = [extractor(text) for text in test_texts]
        model = MultinomialNaiveBayes(alpha=1.0).fit(train_docs, train_y.tolist())
        guesses[name] = model.predict(test_docs)
        row = {"test": compute_metrics(test_y, guesses[name]), "vocab": len(model.vocab),
               "without_hits": sum(not any(token in model.word_to_idx for token in doc)
                                   for doc in test_docs)}
        if with_cv:
            row["cv"] = stratified_kfold_cv(train_docs, train_y, [1.0], seed=SEED)[0]
        result["models"][name] = row
        if name == "E":
            negation = [[token for token in doc if token.startswith("否定:")] for doc in test_docs]
            known = [any(token in model.word_to_idx for token in doc) for doc in negation]
            result["negation"] = {
                "vocab": sum(token.startswith("否定:") for token in model.vocab),
                "generated_reviews": sum(map(bool, negation)), "matched_reviews": sum(known),
            }
    changed = guesses["C"] != guesses["E"]
    gained = changed & (guesses["E"] == test_y)
    lost = changed & (guesses["C"] == test_y)
    result["negation"].update({
        "changed": int(changed.sum()), "gained": int(gained.sum()), "lost": int(lost.sum()),
        "changed_with_known_negation": sum(m and bool(c) for m, c in zip(known, changed)),
        "gained_with_known_negation": sum(m and bool(c) for m, c in zip(known, gained)),
        "lost_with_known_negation": sum(m and bool(c) for m, c in zip(known, lost)),
    })
    if with_cv:
        result["negation"]["changed_ids"] = [i for i, diff in zip(test_ids, changed) if diff]
    return result


def run(public_csv, public_only=False):
    teaching = None if public_only else load_raw_dataset(str(ROOT / "data/takeout_reviews_raw.csv"))
    public, provenance = load_public_reviews(public_csv, teaching[1] if teaching else [])
    public_split = stratified_split(*public, seed=SEED)
    assert not set(map(normalized, public_split[1])) & set(map(normalized, public_split[4]))
    results = {
        "source_url": PUBLIC_URL, "sha256": PUBLIC_SHA256, "seed": SEED, "public_data": provenance,
        "lexicon": {"words": len(DOMAIN_DICT), "max_length": MAX_WORD_LEN,
                    "filtered": len(STOPWORDS), "negators": sorted(NEGATION_WORDS),
                    "modifiers": sorted(NEGATION_MODIFIERS)},
        "public": evaluate_models(public_split),
    }
    if teaching:
        teaching_split = stratified_split(*teaching, seed=SEED)
        config, _, frozen, _, _ = select_model(teaching_split[1], teaching_split[2])
        transfer_docs = [features(text, config) for text in public_split[4]]
        results["teaching"] = evaluate_models(teaching_split, with_cv=True)
        results["transfer"] = {
            "config": config["id"], "alpha": config["alpha"],
            "test": compute_metrics(public_split[5], frozen.predict(transfer_docs)),
            "without_hits": sum(not any(token in frozen.word_to_idx for token in doc)
                                for doc in transfer_docs),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Pinned waimai_10k CSV")
    parser.add_argument("--public-only", action="store_true", help="Skip the bundled teaching corpus")
    parser.add_argument("--output", type=Path, default=ROOT / "results/supplemental_evaluation.json")
    args = parser.parse_args()
    results = run(args.dataset, public_only=args.public_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
