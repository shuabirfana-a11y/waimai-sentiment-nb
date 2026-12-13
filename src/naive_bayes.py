"""
纯 NumPy 实现的多项式朴素贝叶斯（Multinomial Naive Bayes）文本分类器。
对应课程网站 ch5-ml 中的朴素贝叶斯原理：
  - 先验概率 P(c)
  - 带拉普拉斯平滑（alpha）的条件概率 P(w | c)
  - 对数空间求和，避免连乘导致的数值下溢
  - 词项对数似然比贡献解释，方便分析单条样本的判定依据
"""

from collections import Counter
from math import isfinite
import numpy as np


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0):
        if not isfinite(alpha) or alpha <= 0:
            raise ValueError("平滑系数 alpha 必须大于 0")
        self.alpha = float(alpha)
        self.vocab: list[str] = []
        self.word_to_idx: dict[str, int] = {}
        self.class_log_prior: dict[int, float] = {}
        self.feature_log_prob: dict[int, np.ndarray] = {}
        self.class_word_totals: dict[int, int] = {}
        self.classes: list[int] = []

    def fit(self, tokenized_docs: list[list[str]], labels: list[int]) -> "MultinomialNaiveBayes":
        if not tokenized_docs or len(tokenized_docs) != len(labels) or set(labels) != {0, 1}:
            raise ValueError("需要等长的训练文本和标签，且包含 0、1 两类")
        labels_arr = np.asarray(labels, dtype=int)
        self.classes = sorted(set(labels_arr.tolist()))
        n_docs = len(tokenized_docs)

        # 构建词表
        vocab_set = set()
        for tokens in tokenized_docs:
            vocab_set.update(tokens)
        if not vocab_set:
            raise ValueError("训练词表为空")
        self.vocab = sorted(vocab_set)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        vocab_size = len(self.vocab)

        # 统计各类别的先验概率与词频条件概率
        for c in self.classes:
            c_docs = [doc for doc, y in zip(tokenized_docs, labels_arr) if y == c]
            self.class_log_prior[c] = float(np.log(len(c_docs) / n_docs))

            counts = np.zeros(vocab_size, dtype=np.float64)
            for token, count in Counter(token for doc in c_docs for token in doc).items():
                counts[self.word_to_idx[token]] = count

            total_words = float(counts.sum())
            self.class_word_totals[c] = int(total_words)
            # 拉普拉斯平滑：P(w | c) = (count(w, c) + alpha) / (total_words_c + alpha * |V|)
            probs = (counts + self.alpha) / (total_words + self.alpha * vocab_size)
            self.feature_log_prob[c] = np.log(probs)

        return self

    def _joint_log_likelihood(self, tokens: list[str]) -> dict[int, float]:
        if not self.classes:
            raise ValueError("请先训练模型")
        scores = {}
        for c in self.classes:
            score = self.class_log_prior[c]
            log_probs = self.feature_log_prob[c]
            for token in tokens:
                idx = self.word_to_idx.get(token)
                if idx is not None:
                    score += float(log_probs[idx])
            scores[c] = score
        return scores

    def predict_proba_one(self, tokens: list[str]) -> dict[int, float]:
        log_scores = self._joint_log_likelihood(tokens)
        # log-sum-exp 数值稳定归一化
        max_log = max(log_scores.values())
        exp_scores = {c: float(np.exp(s - max_log)) for c, s in log_scores.items()}
        total = sum(exp_scores.values())
        return {c: v / total for c, v in exp_scores.items()}

    def predict(self, tokenized_docs: list[list[str]]) -> np.ndarray:
        preds = []
        for tokens in tokenized_docs:
            scores = self._joint_log_likelihood(tokens)
            preds.append(max(scores, key=scores.get))
        return np.asarray(preds, dtype=int)

    def explain_prediction(self, tokens: list[str]) -> dict:
        """把总对数优势分解为先验项和按出现次数累计的词项贡献。"""
        probs = self.predict_proba_one(tokens)
        pred = max(probs, key=probs.get)
        contributions = []
        token_counts = Counter(tokens)
        for token, count in token_counts.items():
            idx = self.word_to_idx.get(token)
            if idx is not None:
                llr = float(self.feature_log_prob[1][idx] - self.feature_log_prob[0][idx])
                contributions.append((token, count * llr))
        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        prior_delta = self.class_log_prior[1] - self.class_log_prior[0]
        return {
            "pred": pred,
            "prob_pos": probs.get(1, 0.0),
            "prob_neg": probs.get(0, 0.0),
            "contributions": contributions,
            "prior_delta": prior_delta,
            "log_odds": prior_delta + sum(score for _, score in contributions),
            "known_count": sum(count for token, count in token_counts.items() if token in self.word_to_idx),
            "feature_count": len(tokens),
            "unknown": [token for token in token_counts if token not in self.word_to_idx],
        }

    def top_indicative_words(self, top_k: int = 10) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """返回对正面/负面最具区分度的前 top_k 个词项（按对数似然比排序）。"""
        llr = self.feature_log_prob[1] - self.feature_log_prob[0]
        pos_indices = np.argsort(llr)[::-1][:top_k]
        neg_indices = np.argsort(llr)[:top_k]
        top_pos = [(self.vocab[i], float(llr[i])) for i in pos_indices]
        top_neg = [(self.vocab[i], float(llr[i])) for i in neg_indices]
        return top_pos, top_neg
