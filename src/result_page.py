"""将实测 JSON 中的结果排成可在浏览器直接打开的 HTML。"""

from html import escape


def write_result_page(report, path):
    rows = []
    for item in report["ablations"]:
        cv = item["cv"]["acc_mean"]
        test = item["test"]
        rows.append(
            f'<tr><th>{item["id"]}　{escape(item["name"])}</th>'
            f'<td>{item["alpha"]:g}</td><td>{item["vocab_size"]}</td><td>{cv:.2%}</td>'
            f'<td>{test["accuracy"]:.2%}</td><td>{test["f1"]:.2%}</td></tr>'
        )

    choice = report["selected"]
    test = choice["test"]
    split = report["split"]
    total = len(split["test_ids"])
    errors = []
    for item in report["predictions"]:
        if item["pred"] != item["label"]:
            errors.append(
                f'<li><code>{escape(item["id"])}</code>　{escape(item["text"])}'
                f' <span>正面得分 {item["prob_pos"]:.1%}</span></li>'
            )

    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>校园外卖短评情感分类</title>
<style>
*{{box-sizing:border-box}} body{{background:#f5f7f8;color:#162b3a;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}}
main{{max-width:1080px;margin:0 auto;padding:32px 26px}} h1{{font-size:30px;margin:0}}
p{{margin:5px 0 16px;color:#506475}} h2{{margin:0 0 10px;font-size:17px}} code{{font-family:Consolas,monospace}}
section{{border:1px solid #d9e2e8;background:#fff;border-radius:8px;padding:16px 20px;margin-bottom:16px}}
.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:7px 0 16px}} .metrics div{{color:#506475;font-size:13px}}
.metrics strong{{display:block;font-size:23px;color:#136a6a}} .table-wrap{{overflow:auto}}
table{{width:100%;border-collapse:collapse;white-space:nowrap}} th,td{{padding:7px 10px;border-bottom:1px solid #e2e8ec;text-align:right;font-size:14px}}
th:first-child{{text-align:left}} thead{{color:#3b576b;background:#eef4f7}} ul{{margin:0;padding-left:20px}}
li{{margin:6px 0}} li span{{color:#506475}}
@media(max-width:640px){{main{{padding:18px 12px}} .metrics{{grid-template-columns:1fr}} h1{{font-size:24px}}}}
</style>
<main>
<h1>校园外卖短评情感分类</h1>
<p>多项式朴素贝叶斯 · 训练 {len(split["train_ids"])} 条 · 原留出 {total} 条 · 随机种子 {report["seed"]}</p>
<section>
<h2>由训练集五折交叉验证选出的模型</h2>
<div class="metrics">
<div><strong>{choice["id"]}　α={choice["alpha"]:g}</strong>{escape(choice["name"])}</div>
<div><strong>{choice["cv"]["acc_mean"]:.2%}</strong>训练集五折平均准确率</div>
<div><strong>{test["accuracy"]:.2%}</strong>原留出集准确率（{test["tp"]+test["tn"]}/{total}）</div>
</div>
<p>原留出集 F1 {test["f1"]:.2%}　·　TN {test["tn"]}　FP {test["fp"]}　FN {test["fn"]}　TP {test["tp"]}</p>
</section>
<section>
<h2>固定平滑系数下的五组对照</h2>
<div class="table-wrap"><table>
<thead><tr><th>方案</th><th>α</th><th>词表</th><th>五折准确率</th><th>留出准确率</th><th>留出 F1</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
</section>
<section><h2>原留出集误判</h2><ul>{''.join(errors) or '<li>本次全部预测正确</li>'}</ul></section>
</main></html>
"""
    path.write_text(html, encoding="utf-8")
