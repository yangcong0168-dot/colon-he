"""Build a self-contained, Chinese-language report from the public case outputs."""

import argparse
import base64
import csv
from html import escape
from io import BytesIO
import json
import mimetypes
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def embed(path):
    kind = mimetypes.guess_type(path.name)[0]
    return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build(delivery, reports):
    main = load(reports / "impc_test.json")["selected"]
    new = load(reports / "impc_replication/results.json")
    alt = new["frozen_model"]
    covers = load(reports / "coverage_test.json")
    availability = load(reports / "impc_public_coverage/summary.json")
    ext = load(reports / "impc_area_association.json")
    stats = load(reports / "statistics_3v3_comparison.json")
    challenged = load(reports / "atrophy_challenge/summary.json")
    atrophy = challenged["groups"]["heldout_mouse_unet"]["all_atropic_pooled"]
    alternative = load(reports / "crypt_replication/results.json")["arms"]
    source_arm = alternative["shan_camera"]["released_fraction"]
    better = alternative["independent_whitepoint"]["released_fraction"]
    mask_check = load(reports / "experimental_mask_agreement/results.json")["native"]
    other_figure = delivery / "IMPC_crypt_comparison/overlay.png"
    independent_picture = ""
    if other_figure.is_file():
        with Image.open(other_figure) as source:
            source.thumbnail((1600, 1300), Image.Resampling.LANCZOS)
            preview = BytesIO()
            source.convert("RGB").save(
                preview, format="JPEG", quality=88, optimize=True
            )
        thumbnail = base64.b64encode(preview.getvalue()).decode("ascii")
        independent_picture = f'<img loading="lazy" alt="预先按鼠号选定的第一张公开横切图上的研究版隐窝预测" src="data:image/jpeg;base64,{thumbnail}"><p class="caption"><a href="IMPC_crypt_comparison/overlay.png">放大查看原分辨率叠图</a> · <a href="IMPC_crypt_comparison/experimental_result.json">本图研究版测量</a></p>'
    atrophy_figure = delivery / "Shan_holdout/atrophy_challenge.png"
    detail = ""
    if atrophy_figure.is_file():
        detail = f'<img loading="lazy" alt="重度萎缩隐窝的原始 H&E、人工轮廓与整鼠留出模型，包含零覆盖和高覆盖示例" src="{embed(atrophy_figure)}">'
    extra = ""
    if (reports / "impc_expansion/results.json").is_file():
        expansion = load(reports / "impc_expansion/results.json")["added_test"]
        fit = load(reports / "impc_expansion/model_lock.json")
        old, fresh = expansion["frozen"], expansion["expanded"]
        diff = expansion["paired_change_mae_expanded_minus_frozen"]
        lo, hi = diff["bootstrap_95"]
        extra = f"<h3>扩大有评分训练集后</h3><p>加入 {fit['n_added_train_mice']} 只有原始切片评分的新训练鼠后，用 {fresh['n_mice']} 只来自不同新窝别的鼠作独立比较。原模型 MAE {old['single_section_mouse_macro_mae']:.3f}，扩充模型 {fresh['single_section_mouse_macro_mae']:.3f}，差值 {diff['estimate']:+.3f} 分（鼠级 95% 区间 {lo:+.3f} 至 {hi:+.3f}）。原模型和扩充模型在打开这些评分前已锁定。使用网页时默认调用原模型。</p>"
    cases = []
    for folder, name, explanation in (
        (
            "IMPC_example",
            "人工上皮评分 3 的横切图",
            "黏膜轮廓进入玻片背景。软件保留上皮估分，隐窝面积进入复核。",
        ),
        (
            "IMPC_low_example",
            "人工上皮评分 0 的横切图",
            "图中的组织部分超出画面。金色标出了检出的隐窝，可见仍有漏分。",
        ),
    ):
        s = load(delivery / folder / "analysis/summary.json")
        source = load(delivery / folder / "source.json")
        raw = s["crypt_area_pct"]
        measured = "待复核" if raw is None else f"{raw:.2f}%"
        grade = s["impc_epithelial_injury"]
        cases.append(f'''<article><h3>{name}</h3>
<p>软件估分 <strong>{grade["score"]:.2f} / 3</strong>，隐窝占黏膜面积 <strong>{measured}</strong>。{explanation}</p>
<img loading="lazy" alt="左侧原图，右侧青色为模型黏膜边界，金色为隐窝预测" src="{embed(delivery / folder / "analysis/overlay.png")}">
<p class="caption">IMPC / Wellcome Sanger Institute / 3i，S-BIAD3147，CC BY 4.0。软件叠图。
<a href="{escape(source["source_url"], quote=True)}">原始图像</a> · <a href="{folder}/analysis/summary.json">本图结果 JSON</a></p></article>''')
    with (reports / "coverage_test.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        measurements = "".join(
            f"<tr><td>{escape(r['sample_id'])}</td><td>{float(r['reference_pct']):.2f}%</td><td>{float(r['predicted_pct']):.2f}%</td></tr>"
            for r in csv.DictReader(stream)
        )
    summary_table = f"""<table><thead><tr><th>评估</th><th>样本</th><th>连续分数平均绝对误差</th><th>整数分级一致率</th></tr></thead><tbody>
<tr><td>原始锁定测试集</td><td>{main["n_mice"]} 只，{main["n_sections"]} 张</td><td>{main["single_section_mouse_macro_mae"]:.3f} / 3</td><td>{main["exact_rounded_grade_accuracy_mouse_macro"]:.1%}</td></tr>
<tr><td>新实验日期和新窝别，同中心</td><td>{new["scored_mice"]} 只，{new["scored_sections"]} 张</td><td>{alt["mae_0_3"]:.3f} / 3</td><td>{alt["rounded_accuracy"]:.1%}</td></tr></tbody></table>"""
    source_3 = '<a href="https://doi.org/10.1371/journal.pone.0252429">Shan 原文</a> · <a href="https://web.mousephenotype.org/impress/pdf?procID=235">IMPC 原始盲评方案</a>'
    document = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>小鼠结肠 H&amp;E 单图分析 · 结果报告</title><style>
:root{{color-scheme:light;font-family:Inter,"Microsoft YaHei",system-ui,sans-serif;background:#f5f6f3;color:#172b2a}}
body{{margin:0}}main{{max-width:980px;margin:0 auto;padding:36px 24px 80px}}header{{border-top:5px solid #176965;padding:18px 0 8px}}
h1{{font-size:clamp(27px,4vw,42px);margin:8px 0 15px;line-height:1.25}}h2{{font-size:24px;margin:36px 0 12px}}h3{{font-size:19px;margin:0 0 6px}}
p{{line-height:1.75;margin:8px 0 12px}}a{{color:#005c65;text-underline-offset:3px}}img{{width:100%;height:auto;display:block;margin:12px 0}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0}}td,th{{text-align:left;border-bottom:1px solid #c8d2ce;padding:10px 8px}}th{{font-size:14px;color:#335454}}
article{{border:1px solid #d6deda;background:#fff;padding:18px;margin:15px 0;border-radius:8px}}.caption{{font-size:13px;color:#425851}}.note{{border-left:4px solid #9f6b1f;background:#faf3e8;padding:12px 16px}}
@media(max-width:600px){{main{{padding:18px 13px 48px}}td,th{{padding:7px 4px;font-size:13px}}article{{padding:11px}}}}
@media print{{main{{padding:0}}article,table,figure{{break-inside:avoid}}body{{background:white}}}}
</style></head><body><main><header><h1>小鼠结肠 H&amp;E 单图分析</h1><p>输入单个横切肠环。软件自动勾出黏膜和隐窝，再独立估计本张切片的上皮损伤分项。图像、分数和示例均来自公开研究。</p></header>
<p>实际下载 1,954 张 IMPC 原图，1,916 张、958 只小鼠符合完整图像和原始评分的分析要求。主队列按鼠分为 441 只训练、139 只验证、154 只测试。同一只鼠的两张切片总在同一组。另有 37 只作独立复测，扩充研究另外使用 92 只训练、32 只验证、63 只测试。<a href="Scored_photo_index.csv">逐张下载地址、真实评分与分组 CSV</a></p>
<h2>上皮损伤分级</h2>{summary_table}
<p>评分保留原始 0–3 分标度的小数，整数分级为四舍五入。主测试按鼠重采样得到 MAE 95% 区间 0.239–0.298，新日期和窝别的区间为 0.359–0.565。原主测试集中软件实际给分 {availability["n_grades_released"]}/{availability["n_photos"]} 张，其余进入图像质控复核。{source_3}</p>
{extra}<div class="note"><strong>与你的实验有关的限制</strong><p>原 IMPC 方法使用 1.5% DSS 处理 7 天，第 10 天取材。你的是 2.5% DSS、10 天的 CD4-Cre Opa1 KO。你自己的切片没有参与验证。实验图可以用来产生探索性读数，逐鼠汇总时请保留所有待复核和缺失结果。</p></div>
<h2>隐窝占黏膜的面积</h2>
<p>下列三张 Shan 横切图有原始专家轮廓。用自动预测的隐窝除以自动预测的黏膜，再与人工面积比例对照，按鼠等权的平均绝对误差为 <strong>{covers["mouse_macro_mae_pp"]:.2f} 个百分点</strong>。735 个手勾隐窝中 733 个原标为正常，另外 2 个为轻度增生。这个样本不足以衡量萎缩隐窝的分割精度，且原始 Shan 权重可能见过同源图像。</p>
<table><thead><tr><th>横切图</th><th>人工勾画</th><th>自动测量</th></tr></thead><tbody>{measurements}</tbody></table>
<img loading="lazy" alt="专家勾画与模型分割逐像素比较。绿色重叠，紫红色漏分，橙色多分" src="{embed(delivery / "Shan_holdout/crypt_error_detail.png")}">
<p class="caption">上行为与下行不重叠的候选视野中像素误差居中的一块，下行为漏检面积最大的一块。每一行均展示同一位置，各列依次为原图、人工轮廓和模型误差。Shan 等，OSF s93hw。</p>
<h3>专门检查萎缩隐窝</h3>
<p>另取两只带有萎缩标签的小鼠，每次只用其余开发鼠训练一个隐窝模型。在专家划定的黏膜内，模型对 {atrophy["eligible"]} 个萎缩隐窝中的 <strong>{atrophy["at_least_half"]} 个覆盖了至少一半</strong>，有 <strong>{atrophy["zero_overlap"]} 个完全漏掉</strong>。这些漏检都集中在同一只鼠。这个结果只涵盖仍可被专家识别的隐窝。</p>{detail}
<p>换到 IMPC 相机图后，事先固定的 {ext["selected_mice"]} 只鼠中有 <strong>{ext["raw"]["zero_gland_with_mucosa"]} 张原图未检出隐窝</strong>，隐窝占比与人工上皮分的相关为 ρ = {ext["raw"]["spearman_rho"]:.3f}。软件将零检出或异常黏膜分母标为待复核。</p>
<h3>换一套模型后，漏检有改善吗？</h3>
<p>再用 20 只新鼠的横切图检验。原 Shan 网络只有 {source_arm["coverage"]}/20 张能给出隐窝面积；用独立训练的隐窝网络加玻片白点校正，{better["coverage"]}/20 张均检出了隐窝。面积比例与人工上皮损伤评分的秩相关为 ρ = {better["spearman_rho"]:.3f}（按鼠 95% 区间 {better["bootstrap_95_percentile"][0]:.3f} 至 {better["bootstrap_95_percentile"][1]:.3f}）。这些图有逐切片病理分，缺少人工隐窝轮廓，单张绝对面积误差尚未知。研究版可单独运行并查看叠图。</p>{independent_picture}
<p>为检查这个研究入口真正圈到的位置，又在 Shan 两只保留鼠的三张人工标注图上运行相同软件。原色图端到端隐窝 Dice 为 {mask_check["end_to_end_crypt_dice"]:.3f}，隐窝占比误差为 {mask_check["absolute_error_pp"]:.2f} 个百分点。图中几乎全部人工隐窝标为正常。在 IMPC 示例上，尺标附近的一处玻片背景也被误圈为隐窝。</p>
<h2>可直接上传的示例</h2><p>想在同一次上传中查看两套输出，可选择<a href="IMPC_crypt_comparison/impc_calibrated.ome.tif">这张已校准的 OME-TIFF</a>，勾选“同时运行探索性隐窝模型”。原生图像来自 20 鼠复测中预先按编号排列的第一只鼠。</p>{"".join(cases)}
<h2>每组 3 只的统计示例</h2><p>公开的 3 只 DSS 鼠与 3 只 naïve 鼠，平均隐窝占比分别为 {stats["groups"]["DSS"]["mean_pct"]:.2f}% 与 {stats["groups"]["naive"]["mean_pct"]:.2f}%。先在鼠内汇总，以小鼠为独立单位。双侧精确置换 p = {stats["two_group_comparison"]["p_two_sided"]:.2f}。此处展示统计脚本的真实运行结果。</p>
<p><a href="Statistics_3v3/analysis/statistics/mice.csv">逐鼠 CSV</a> · <a href="Teammate_Python_Modules.zip">队友独立 Python 模块</a> · <a href="Colon_HE_GitHub.zip">完整源码包</a></p>
<h2>测试结果图</h2><img loading="lazy" alt="主测试上皮评分、混淆矩阵、人工与自动面积和 Shan 相对评分" src="{embed(reports / "performance.png")}">
</main></body></html>'''
    path = delivery / "Analysis_Results.html"
    path.write_text(document, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery", type=Path)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = p.parse_args()
    build(args.delivery, args.reports)
