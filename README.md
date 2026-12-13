# 外卖短评的朴素贝叶斯情感分类

《人工智能导论》实验四。用 NumPy 实现多项式朴素贝叶斯，比较字级特征、词典分词及局部否定。数据划分固定为种子 42。

## 复现公开语料实验

使用 Python 3.9 或以上版本，在仓库根目录运行：

```sh
python -m pip install -r requirements.txt
curl -fL "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/032ed697ea6b37f6b99b2203c8fdbe0a9b47fd3e/datasets/waimai_10k/waimai_10k.csv" -o waimai_10k.csv
python supplemental_experiment.py --dataset waimai_10k.csv --public-only --output results/public_evaluation.json
```

源数据是 [ChineseNlpCorpus 的 waimai_10k](https://github.com/SophonPlus/ChineseNlpCorpus/blob/032ed697ea6b37f6b99b2203c8fdbe0a9b47fd3e/datasets/waimai_10k/waimai_10k.csv)。脚本核对固定版本的 SHA-256，在切分前按规范化文本去重，并全部移除标签冲突的重复文本。保留 11,898 条，分层切为 9,519 条训练、2,379 条测试。

| 固定 α＝1 的方案 | 测试准确率 | 正类 F1 |
| --- | ---: | ---: |
| 词典分词、过滤（C） | 86.13% | 79.32% |
| C 加局部否定（E） | 86.84% | 80.13% |
| 字级单字与相邻双字 | 88.15% | 81.85% |
| 全预测为训练集多数类 | 66.75% | 0.00% |

## 教学样本实验

如果本地已有 `data/takeout_reviews_raw.csv`（`id,label,text` 三列，正负各 100 条），可运行：

```sh
python main.py
python main.py --text "配送有点慢，但味道不错。"
python supplemental_experiment.py --dataset waimai_10k.csv
```

打开 `results/result.html` 查看该实验的运行页。训练阶段用分层五折选取特征和 α。用于报告的汇总见 [supplemental_evaluation.json](results/supplemental_evaluation.json)。两份 CSV 均从本地读取。

## 代码

- `src/naive_bayes.py` 实现加性平滑、对数打分和词项贡献。
- `src/preprocess.py` 实现前向最大匹配、停用词和局部否定特征。
- `main.py` 运行教学样本实验、输出图表和单条短评解释。
- `supplemental_experiment.py` 评估字级对照、公开语料对照和只用教学训练数据拟合的迁移模型。

课程参考：[机器学习实验室 · 朴素贝叶斯](https://relumeow.top/AIIntroduceCourse/ch5-ml/index.html#bayes)。
