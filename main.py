"""
校园外卖评价情感分类实验（多项式朴素贝叶斯，纯 NumPy + 纯 Python 中文预处理）
运行方式：python3 main.py
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from src.naive_bayes import MultinomialNaiveBayes
from src.preprocess import extract_features
from src.result_page import write_result_page

ROOT = Path(__file__).resolve().parent
SEED = 42
ALPHAS = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0)
CONFIGS = [
    {"id": "A", "name": "基础一元词袋", "alpha": 0.1, "stop": False, "bigram": False, "negation": False},
    {"id": "B", "name": "标准平滑一元词袋", "alpha": 1.0, "stop": False, "bigram": False, "negation": False},
    {"id": "C", "name": "过滤停用词与菜名", "alpha": 1.0, "stop": True, "bigram": False, "negation": False},
    {"id": "D", "name": "C + 分句内相邻二元词组", "alpha": 1.0, "stop": True, "bigram": True, "negation": False},
    {"id": "E", "name": "C + 局部否定词组", "alpha": 1.0, "stop": True, "bigram": False, "negation": True},
]
DEMO_TEXTS = [
    "配送很快，送到还是热的，肉质鲜嫩性价比很高！",
    "等了一个多小时菜凉透了，包装破损汤漏了一袋子。",
    "虽然配送稍微慢了五分钟，但是味道正宗分量很足。",
    "包装看着挺好，但是米饭夹生，味道太咸并不好吃。",
]

def features(text, config):
    return extract_features(
        text, remove_stopwords=config["stop"], use_bigram=config["bigram"],
        use_negation=config["negation"],
    )


def load_raw_dataset(csv_path: str):
    ids, texts, labels = [], [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["id"])
            texts.append(row["text"].strip())
            labels.append(int(row["label"]))
    if len(set(ids)) != len(ids) or any(not value for value in ids + texts):
        raise ValueError("样本 ID 必须唯一，ID 与评价内容不能为空")
    counts = Counter(labels)
    if set(counts) != {0, 1} or min(counts.values()) < 7:
        raise ValueError("数据必须包含 0、1 两类，每类至少 7 条")
    return ids, texts, np.asarray(labels, dtype=int)


def stratified_split(ids, texts, labels, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in sorted(set(labels.tolist())):
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        n_test = int(round(len(c_idx) * test_ratio))
        test_idx.extend(c_idx[:n_test].tolist())
        train_idx.extend(c_idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return (
        [ids[i] for i in train_idx],
        [texts[i] for i in train_idx],
        labels[train_idx],
        [ids[i] for i in test_idx],
        [texts[i] for i in test_idx],
        labels[test_idx],
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
    }


def stratified_kfold_cv(docs, labels, alphas, k=5, seed=42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in sorted(set(labels.tolist())):
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        for i, idx in enumerate(c_idx):
            folds[i % k].append(int(idx))

    results = []
    for alpha in alphas:
        accs, f1s = [], []
        for val_fold in range(k):
            val_idx = folds[val_fold]
            tr_idx = [i for f_i, fold in enumerate(folds) if f_i != val_fold for i in fold]
            model = MultinomialNaiveBayes(alpha=alpha)
            model.fit([docs[i] for i in tr_idx], labels[tr_idx].tolist())
            preds = model.predict([docs[i] for i in val_idx])
            m = compute_metrics(labels[val_idx], preds)
            accs.append(m["accuracy"])
            f1s.append(m["f1"])
        results.append({
            "alpha": alpha,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "fold_accuracy": accs,
            "fold_f1": f1s,
        })
    return results


def select_model(train_texts, train_labels):
    """用训练集五折验证选特征，再在胜出特征上选 alpha。"""
    candidates = []
    for config in CONFIGS:
        docs = [features(text, config) for text in train_texts]
        cv = stratified_kfold_cv(docs, train_labels, [config["alpha"]], seed=SEED)[0]
        candidates.append((config, docs, cv))
    # 特征方案同分时选验证 F1 较高者，再按 A–E 原顺序。
    config, docs, _ = max(candidates, key=lambda row: (row[2]["acc_mean"], row[2]["f1_mean"]))
    curve = stratified_kfold_cv(docs, train_labels, ALPHAS, seed=SEED)
    chosen = max(curve, key=lambda row: (row["acc_mean"], row["f1_mean"], row["alpha"]))
    selected = dict(config, alpha=chosen["alpha"])
    model = MultinomialNaiveBayes(selected["alpha"]).fit(docs, train_labels.tolist())
    return selected, chosen, model, candidates, curve


def summarize_prediction(model, text, config):
    tokens = features(text, config)
    return {"text": text, "features": tokens, **model.explain_prediction(tokens)}


def run_experiment(dataset_path):
    ids, texts, labels = load_raw_dataset(dataset_path)
    tr_ids, tr_texts, tr_y, te_ids, te_texts, te_y = stratified_split(ids, texts, labels, seed=SEED)
    config, cv, model, candidates, curve = select_model(tr_texts, tr_y)

    # 在模型配置确定后，才计算固定留出集上的各组结果。
    ablations = []
    for cfg, docs, validation in candidates:
        fitted = MultinomialNaiveBayes(cfg["alpha"]).fit(docs, tr_y.tolist())
        test_docs = [features(text, cfg) for text in te_texts]
        test_metrics = compute_metrics(te_y, fitted.predict(test_docs))
        counts = Counter(word for doc in docs for word in doc)
        ablations.append({
            **cfg, "vocab_size": len(fitted.vocab), "singletons": sum(n == 1 for n in counts.values()),
            "negation_terms": sum(word.startswith("否定:") for word in counts),
            "cv": validation, "test": test_metrics,
        })
    predictions = []
    for sample_id, text, label in zip(te_ids, te_texts, te_y.tolist()):
        predictions.append({"id": sample_id, "label": label, **summarize_prediction(model, text, config)})
    metrics = compute_metrics(te_y, np.array([row["pred"] for row in predictions]))
    pos, neg = model.top_indicative_words(top_k=6)
    report = {
        "seed": SEED,
        "source": dataset_path.name,
        "data_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "split": {
            "train_ids": tr_ids, "test_ids": te_ids,
            "train_labels": dict(Counter(tr_y.tolist())), "test_labels": dict(Counter(te_y.tolist())),
            "shared_exact_texts": len(set(tr_texts) & set(te_texts)),
        },
        "selection_policy": "固定五折，准确率优先、同分用 F1。alpha 仍并列时选较大值。",
        "ablations": ablations,
        "alpha_cv": curve,
        "selected": {**config, "vocab_size": len(model.vocab), "cv": cv, "test": metrics},
        "predictions": predictions,
        "demos": [summarize_prediction(model, text, config) for text in DEMO_TEXTS],
        "top_words": {"positive": pos, "negative": neg},
    }
    return report


def setup_plots():
    global plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    preferred = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "PingFang SC", "Arial Unicode MS"]
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((font for font in preferred if font in available), None)
    if chinese is None:
        raise RuntimeError("绘制中文图表需要中文字体，例如 Microsoft YaHei 或 Noto Sans CJK SC。可用 --no-plots 只生成数值结果。")
    plt.rcParams["font.sans-serif"] = [chinese, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_alpha_curve(cv_results, out_path):
    alphas = [r["alpha"] for r in cv_results]
    x = np.arange(len(alphas))
    accs = [r["acc_mean"] * 100 for r in cv_results]
    f1s = [r["f1_mean"] * 100 for r in cv_results]

    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    ax.plot(x, accs, marker="o", linewidth=2.2, color="#1E3A5F", label="5 折平均准确率 (%)")
    ax.plot(x, f1s, marker="s", linewidth=2.0, linestyle="--", color="#2E7D32", label="5 折平均 F1 (%)")
    for xi, acc_v in zip(x, accs):
        ax.annotate(f"{acc_v:.1f}%", (xi, acc_v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9.5, color="#1E3A5F")
    ax.set_xticks(x)
    ax.set_xticklabels([str(a) for a in alphas], fontsize=10)
    ax.set_xlabel("加性平滑系数 α", fontsize=10.5)
    ax.set_ylabel("指标得分 (%)", fontsize=10.5)
    ax.set_title("平滑系数 α 对 5 折交叉验证性能的影响（最优特征方案）", fontsize=11.5, fontweight="bold", pad=34)
    ax.set_ylim(max(60, min(min(accs), min(f1s)) - 6), min(102, max(max(accs), max(f1s)) + 6))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(ablation_rows, out_path):
    names = [r["id"] for r in ablation_rows]
    cv_accs = [r["cv"]["acc_mean"] * 100 for r in ablation_rows]
    te_accs = [r["test"]["accuracy"] * 100 for r in ablation_rows]
    te_f1s = [r["test"]["f1"] * 100 for r in ablation_rows]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=200)
    b1 = ax.bar(x - w, cv_accs, width=w, color="#1E3A5F", label="5 折交叉验证准确率")
    b2 = ax.bar(x, te_accs, width=w, color="#2B7A78", label="原留出集准确率")
    b3 = ax.bar(x + w, te_f1s, width=w, color="#D97706", label="原留出集 F1")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=8.5, color="#1F2933")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("指标得分 (%)", fontsize=10.5)
    ax.set_title("特征方案对照", fontsize=11.5, fontweight="bold", pad=34)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_top_words(top_pos, top_neg, out_path):
    items = list(reversed(top_neg[:6])) + list(reversed(top_pos[:6]))
    words = [w for w, _ in items]
    scores = [s for _, s in items]
    colors = ["#C62828" if s < 0 else "#1E3A5F" for s in scores]

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=200)
    y = np.arange(len(words))
    bars = ax.barh(y, scores, color=colors, height=0.65)
    ax.axvline(0, color="#475569", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(words, fontsize=10)
    ax.set_xlabel("对数似然比 log P(w | 正面) - log P(w | 负面)", fontsize=10)
    ax.set_title("最终模型的词项对数似然比（两侧各 6 项）", fontsize=11.5, fontweight="bold", pad=12)
    ax.margins(x=0.18)
    for bar, val in zip(bars, scores):
        offset = 0.05 if val >= 0 else -0.05
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}",
                va="center", ha=ha, fontsize=9.5, color="#1F2933")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(metrics, out_path):
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=200)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测：负面 (0)", "预测：正面 (1)"], fontsize=10.5)
    ax.set_yticklabels(["真实：负面 (0)", "真实：正面 (1)"], fontsize=10.5)
    ax.set_title(
        f"最终模型留出集混淆矩阵（准确率 {metrics['accuracy']*100:.1f}%，F1 {metrics['f1']*100:.1f}%）",
        fontsize=11, fontweight="bold", pad=12
    )
    thresh = cm.max() / 2.0
    labels_text = [["真负例 (TN)", "假正例 (FP)"], ["假负例 (FN)", "真正例 (TP)"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#1F2933"
            ax.text(j, i, f"{cm[i, j]}\n{labels_text[i][j]}",
                    ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_prediction(row, show_text=True):
    if show_text:
        print(f"  {row['text']}")
    if not row["known_count"]:
        print("    证据不足：没有命中训练词表。")
        return
    label = "正面" if row["pred"] == 1 else "负面"
    print(f"    {label}  |  模型 P(正面)={row['prob_pos']:.1%}  |  词项命中 {row['known_count']}/{row['feature_count']}")
    print("    词项贡献：" + "，".join(f"{word} {score:+.2f}" for word, score in row["contributions"][:5]))


def main():
    parser = argparse.ArgumentParser(description="校园外卖短评的多项式朴素贝叶斯实验")
    parser.add_argument("--text", help="用训练集选择并训练模型，再预测输入的一条短评")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="实验结果输出目录")
    parser.add_argument("--no-plots", action="store_true", help="只生成数值结果")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    dataset_path = ROOT / "data/takeout_reviews_raw.csv"
    if args.text is not None:
        ids, texts, labels = load_raw_dataset(dataset_path)
        _, train_texts, train_labels, *_ = stratified_split(ids, texts, labels, seed=SEED)
        config, _, model, _, _ = select_model(train_texts, train_labels)
        print(f"方案 {config['id']}，α={config['alpha']:g}")
        print_prediction(summarize_prediction(model, args.text, config))
        return

    report = run_experiment(dataset_path)
    selected = report["selected"]
    metrics = selected["test"]
    n_train, n_test = (len(report["split"][f"{name}_ids"]) for name in ("train", "test"))
    print("校园外卖短评情感分类 · 多项式朴素贝叶斯")
    print(f"样本 {n_train+n_test} 条  |  训练 {n_train} 条  |  留出 {n_test} 条  |  固定种子 {SEED}")
    print("\n固定平滑系数下的五组对照")
    print("方案     词表     五折准确率     留出准确率     留出 F1")
    for row in report["ablations"]:
        val, test = row["cv"], row["test"]
        print(f" {row['id']}      {row['vocab_size']:>4}        {val['acc_mean']:>7.2%}        {test['accuracy']:>7.2%}      {test['f1']:>7.2%}")
    print(f"\n最终配置  {selected['id']} / {selected['name']} / α={selected['alpha']:g}")
    print(f"训练集五折  准确率 {selected['cv']['acc_mean']:.2%}，F1 {selected['cv']['f1_mean']:.2%}")
    print(f"原留出集    准确率 {metrics['accuracy']:.2%}（{metrics['tp']+metrics['tn']}/{n_test}），F1 {metrics['f1']:.2%}")
    print(f"混淆矩阵    TN={metrics['tn']}，FP={metrics['fp']}，FN={metrics['fn']}，TP={metrics['tp']}")
    print("\n原留出集错例")
    for row in report["predictions"]:
        if row["pred"] != row["label"]:
            truth = "正面" if row["label"] == 1 else "负面"
            print(f"  [{row['id']}] 真实{truth}  {row['text']}")
            print_prediction(row, show_text=False)
    print("\n新输入演示")
    for row in report["demos"]:
        print_prediction(row)

    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_result_page(report, out / "result.html")
    if not args.no_plots:
        setup_plots()
        plot_ablation_comparison(report["ablations"], out / "ablation_comparison.png")
        plot_alpha_curve(report["alpha_cv"], out / "alpha_cv_curve.png")
        plot_top_words(report["top_words"]["positive"], report["top_words"]["negative"], out / "top_word_contributions.png")
        plot_confusion_matrix(metrics, out / "confusion_matrix.png")
    print("\n实验结果已写入输出目录。")


if __name__ == "__main__":
    main()

