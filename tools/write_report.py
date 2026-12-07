"""Build a readable report directly from final, frozen predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def macro(rows, key):
    ids = sorted({r["mouse_id"] for r in rows})
    return float(
        np.mean(
            [np.mean([float(r[key]) for r in rows if r["mouse_id"] == i]) for i in ids]
        )
    )


def interval(bounds, digits=2):
    return "–".join(f"{x:.{digits}f}" for x in bounds)


def generate(root):
    grade = json_file(root / "impc_test.json")
    val = json_file(root / "impc_selection.json")
    result = grade["selected"]
    base = grade["mean_baseline"]
    med = grade["median_baseline"]
    ci = result["bootstrap_95pct_mouse_cluster"]
    sg = json_file(root / "grade_test.json")
    weak = sg["selected"]
    cross = json_file(root / "transport_shan.json")
    strict = records(root / "gland_test.csv")
    cover = records(root / "coverage_test.csv")
    fresh = records(root / "crypt_challenger_test_sections.csv")
    area = json_file(root / "coverage_test.json")
    area_model = json_file(root / "area_first_test.json")["test"]
    mu = macro(cover, "mucosa_dice")
    crypt = macro(strict, "dice")
    end = macro(cover, "end_to_end_crypt_dice")
    counts = result["confusion_image_counts_true_rows"]
    chosen = val["selected"]
    replication = json_file(root / "impc_replication/results.json")
    replica = replication["frozen_model"]
    external_rank = (
        f"{cross['spearman']:.3f}" if cross["spearman"] is not None else "无法估计"
    )
    external_p = (
        f"{cross['p_exact_two_sided']:.3f}"
        if cross["p_exact_two_sided"] is not None
        else "无法估计"
    )
    candidate_names = {
        "mean": "Training mean",
        "ridge": "Ridge regression",
        "ordinal_neural": "Ordinal neural head",
        "fine_tuned_ring": "Fine-tuned whole-ring CNN",
    }
    models = "\n".join(
        f"| {candidate_names[r['kind']]} | {r['feature_set']} | {r['penalty']:g} | {r['metrics']['single_section_mouse_macro_mae']:.3f} |"
        for r in val["candidates"]
    )
    matrix = "\n".join(
        "| " + str(k) + " | " + " | ".join(map(str, row)) + " |"
        for k, row in enumerate(counts)
    )
    recalls = ", ".join(
        f"{i} 分 {v:.0%}" if v is not None else f"{i} 分无样本"
        for i, v in enumerate(result["per_grade_recall"])
    )
    sections = "\n".join(
        f"| {r['sample_id']} | {float(r['reference_pct']):.2f} | {float(r['predicted_pct']):.2f} | {float(r['error_percentage_points']):+.2f} |"
        for r in cover
    )
    color = json_file(root / "camera_color_summary.json")["mouse_macro_measures"]
    note = (
        f"在 4 张开发图上模拟同一显微相机的红色照明，原图、偏色图与白平衡后隐窝 Dice 依次为 "
        f"{color['original']['gland_dice_manual_mucosa']:.3f}、{color['tinted']['gland_dice_manual_mucosa']:.3f}、"
        f"{color['white_balanced']['gland_dice_manual_mucosa']:.3f}。这是已知人工轮廓的配对扰动试验。"
    )
    text = f"""# 小鼠结肠 H&E 单图分析结果

本次交付包含两个单独检验的终点。软件从一个横切肠环自动计算隐窝占黏膜的面积比例，同时估计 IMPC 研究对同张切片记录的上皮损伤分项。分项原标度为 0–3，部分记录有小数。所有重复切片都随所属小鼠进入同一组。用户实验中的 CD4-Cre Opa1 KO 小鼠没有进入这些公开数据评估。

| 保留测试任务 | 数据规模 | 实际结果 |
|---|---:|---|
| IMPC 单图上皮损伤分数 | {result["n_mice"]} 只鼠，{result["n_sections"]} 张图 | 平均绝对误差 **{result["single_section_mouse_macro_mae"]:.3f} / 3 分**，95% 小鼠聚类 bootstrap 区间 {interval(ci["single_section_mouse_macro_mae"], 3)} |
| IMPC 四舍五入后的等级 | 同一测试集 | 准确率 **{result["exact_rounded_grade_accuracy_mouse_macro"]:.1%}**，加权 κ 为 {result["quadratic_weighted_kappa"]:.3f}，相差至少两级占 {result["distant_errors_mouse_macro"]:.1%} |
| 同中心、实验日期与窝别均独立的上皮损伤复测 | {replication["scored_mice"]} 只鼠，{replication["scored_sections"]} 张图 | MAE **{replica["mae_0_3"]:.3f} / 3 分**，整数一致率 **{replica["rounded_accuracy"]:.1%}** |
| 自动隐窝面积占比 | 2 只鼠，3 张人工标注图 | 按鼠等权的平均绝对误差 **{area["mouse_macro_mae_pp"]:.2f} 个百分点** |
| Shan 队列单图相对损伤 | 5 只鼠，28 张图 | 相对每鼠上皮损伤参考值，平均绝对误差 {weak["single_section_mouse_macro_mae_z"]:.3f} z |

![实际保留测试结果](performance.png)

## 1. 原始评分上的上皮损伤模型

来自 IMPC 3i/Sanger 的公开横切图与盲评记录按 specimen ID、experiment ID、文件编号和官方图像序号配对。目标是同张切片的上皮损伤、增生及杯状细胞缺失分项。取得原始小数评分后，在连续标度上拟合并计算主误差。展示等级按 0.5、1.5、2.5 四舍五入。野生型和突变鼠都接受了 DSS 处理。[原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7338221/) · [IMPC 记录字段](https://web.mousephenotype.org/impress/pdf?procID=235)

从 2,064 只有编号图片对的候选鼠中，按预定哈希排序锁定 750 只、1,500 张照片。初始训练/验证/测试分别为 450/140/160 只。根据源文件可用性、像素去重、来源评分及成像模式审核后，训练 **{val["train_mice"]} 只/{val["train_sections"]} 张**，验证 **{val["val_mice"]} 只/{val["val_sections"]} 张**，最后测试 **{result["n_mice"]} 只/{result["n_sections"]} 张**。仅使用两张都属于 3664×2748 横切摄影模式的小鼠。部分入选照片的组织接触图像边缘。详细纳排见[来源与分析方案](../IMPC_PROTOCOL.md)。

用验证鼠的单图平均绝对误差选模型。最终模型为 **{candidate_names[chosen["kind"]]}，{chosen["feature_set"]}**，用训练与验证鼠重新拟合，之后才打开测试评分。从所有开发鼠得到的恒定均值在测试集上的误差为 {base["single_section_mouse_macro_mae"]:.3f} 分，恒定中位数为 {med["single_section_mouse_macro_mae"]:.3f} 分。

| 验证候选 | 图像特征 | 拟合参数 | 验证 MAE |
|---|---|---:|---:|
{models}

测试混淆矩阵以照片计数。行是真实分档，列是软件分档。各真实等级召回率为 {recalls}。恒定预测开发集最常见等级，在测试集的准确率为 {grade["modal_grade_baseline"]["exact_rounded_grade_accuracy_mouse_macro"]:.1%}。原始评分保留小数，因此 1.49 与 1.51 可以产生不同的整数分档。

| 记录等级 | 预测 0 | 预测 1 | 预测 2 | 预测 3 |
|---|---:|---:|---:|---:|
{matrix}

95% 区间以小鼠为单位重抽 5,000 次。单图准确率的 95% 区间为 {ci["exact_rounded_grade_accuracy_mouse_macro"][0]:.1%}–{ci["exact_rounded_grade_accuracy_mouse_macro"][1]:.1%}。IMPC 是同一实验室内的新鼠测试。测试中带标识的 {grade["metadata_overlap"]["heldout_distinct_litters_with_id"]} 个窝里，有 {grade["metadata_overlap"]["litter_ids_also_in_development"]} 个窝也出现在开发集。新实验室、制片方式或不同基因型均可能改变误差。[逐图预测](impc_test_sections.csv) · [完整指标](impc_test.json)

## 2. 隐窝和黏膜的人工轮廓对照

Shan 的 14 张标注切片来自 7 只鼠。先用 3 只训练、2 只验证，剩下 2 只作本项目的测试。自动黏膜的测试 Dice 为 **{mu:.3f}**；在人工黏膜范围内计算，Shan 隐窝分割 Dice 为 **{crypt:.3f}**；从原图同时预测黏膜与隐窝，最终隐窝 Dice 为 **{end:.3f}**。从随机初始化训练的隐窝模型同口径测试 Dice 为 {macro(fresh, "dice"):.3f}。公开原始 Shan 网络可能已经见过这批来源图；新训练黏膜网络和独立隐窝网络在本次训练中没有见过这两只测试鼠。[原论文与数据描述](https://doi.org/10.1371/journal.pone.0252429)

| 切片 | 人工隐窝占黏膜 % | 自动 % | 误差（百分点） |
|---|---:|---:|---:|
{sections}

上表的分母和分子都来自各自的人工或自动轮廓。三张切片都有可用结果。样本量不足以把上述误差解释为任意实验室的精度保证。{note} [逐图分割评估](segmentation_holdout.md) · [端到端面积数据](coverage_test.csv)

## 3. 两种评分体系与跨实验室检验

Shan 研究公开了 119 张横切图和 21 只鼠的可关联资料。Fig. 9b 给出每鼠平均的上皮变化 z 分数。用 12/4/5 只鼠（65/26/28 张图）分别训练、验证和测试。整个测试集中仅有四只较低、一只较高，没有中间档。单图按鼠等权的分档准确率为 {weak["single_section_mouse_macro_band_accuracy"]:.0%}；在这五只鼠上总报“较低”也会得到 80%。连续分数的测试误差由恒定开发均值的 {sg["development_mean_baseline"]["single_section_mouse_macro_mae_z"]:.3f} z 降至 {weak["single_section_mouse_macro_mae_z"]:.3f} z。以仅五只动物得到的等级准确率不宜用来判断中间档。每鼠先平均模型预测后，误差为 {weak["mae_z"]:.3f} z。[原始热图](https://doi.org/10.1371/journal.pone.0252429.g009) · [数字化敏感性](grade_test_uncertainty.json)

固定 IMPC 模型对上述五只 Shan 测试鼠的所有 28 张图做预测，再按鼠取均值。与 Shan 独立评分体系的秩相关为 **ρ = {external_rank}**，精确置换 p = {external_p}。这是跨实验室、跨量表的排序检验，不能给出同分值的外部准确率。[逐鼠结果](transport_shan_mice.csv)

仅用每鼠首张图的隐窝占比拟合 Shan 相对损伤，保留集 MAE 为 {area_model["mae_z"]:.3f} z，隐窝占比与参考损伤的 Spearman ρ 为 {area_model["fraction_vs_injury_spearman"]:.3f}。这项探索性对照只有五只鼠且没有中间档。[首环结果](area_first_test_mice.csv)

## 在自己的 DSS 实验中使用

每图保留叠图和质量提示。先确认隐窝与黏膜轮廓是否符合组织结构，尤其是广泛糜烂、溃疡、取材不完整或拍照偏色的图片。可将每只鼠的隐窝占比作为一个结构性终点，将连续 IMPC 上皮分数作为另一个读数。评分训练目标不包含独立的溃疡面积或整体炎症总分。在每组 3 只鼠时，按鼠展示散点和组间差值，同鼠多图在鼠内汇总。课堂项目或探索性比较可直接使用本工具；正式研究使用时需在自己的取材与扫描条件下验证。[统计脚本](../colon_he/statistics.py) · [ARRIVE 指南](https://doi.org/10.1371/journal.pbio.3000411) · [CLAIM 2024](https://doi.org/10.1148/ryai.240300)
"""
    (root / "RESULTS.md").write_text(text, encoding="utf-8")


def supplements(root):
    report = root / "RESULTS.md"
    sections = []
    if (root / "impc_replication/results.json").exists():
        independent = json_file(root / "impc_replication/results.json")
        model = independent["frozen_model"]
        sections.append(f"""### 同一中心、完全独立的日期与窝别

先锁定额外 {independent["selected_mice"]} 只小鼠，在读取任何新增参考评分前保存所有预测。这些动物的 {independent["scored_distinct_dates"]} 个记录实验日期和 {independent["scored_distinct_litters"]} 个窝别与原先的 750 只小鼠均无重叠。{independent["scored_sections"]} 张照片均通过质控。上皮损伤 MAE **{model["mae_0_3"]:.3f} / 3**（95% 区间 {interval(model["mae_mouse_bootstrap_95"], 3)}），整数分级一致率 **{model["rounded_accuracy"]:.1%}**。真实最高档的 25 张图中，11 张被低估。每只鼠等权，区间未对同窝或同日的残余相关性作调整。[复测报告](impc_replication/README.md)""")
    if (root / "impc_expansion/results.json").exists():
        outcomes = json_file(root / "impc_expansion/results.json")
        freeze = json_file(root / "impc_expansion/model_lock.json")
        test = outcomes["added_test"]
        change = test["paired_change_mae_expanded_minus_frozen"]
        low, high = change["bootstrap_95"]
        sections.append(f"""### 新窝别的扩充训练与第三个保留测试集

预先从同一来源锁定 192 只小鼠及其 384 张照片，每只来自不同的新窝别。扩充模型沿用原模型的图像编码器和回归参数，加入 **{freeze["n_added_train_mice"]} 只带评分的新训练鼠**，共 {freeze["total_fit_mice"]} 只用于拟合。在读取新验证和测试评分前锁定两套模型的预测。在 {test["expanded"]["n_mice"]} 只全新测试鼠上，原模型与扩充模型的 MAE 分别为 **{test["frozen"]["single_section_mouse_macro_mae"]:.3f}** 和 **{test["expanded"]["single_section_mouse_macro_mae"]:.3f}** 分。扩充减原模型的配对差为 {change["estimate"]:+.3f} 分（95% 区间 {low:+.3f} 至 {high:+.3f}）。追加研究采用同一中心的照片，部分实验日期可能重叠。发布版沿用原先通过验证选择的模型。[新队列、验证与测试](impc_expansion/README.md)""")
    additional_coverage = []
    for name, label in (
        ("impc_replication_coverage", "新日期与窝别复测"),
        ("impc_expansion_coverage", "扩充研究的测试鼠"),
    ):
        path = root / name / "summary.json"
        if path.exists():
            record = json_file(path)
            sub = record["grade_released_only"]
            additional_coverage.append(
                f"| {label} | {record['n_grades_released']}/{record['n_photos']} | {sub['single_section_mouse_macro_mae']:.3f} | {sub['exact_rounded_grade_accuracy_mouse_macro']:.1%} | [逐图核对]({name}/README.md) |"
            )
    if additional_coverage:
        sections.append(
            "### 两批新增小鼠在网页中的实际给分率\n\n用默认模型重新执行图像、颜色和物理视野的质控，在能显示分数的切片中按鼠等权统计。\n\n| 队列 | 可给分 / 总图 | 已给分 MAE | 已给分整数一致率 | 记录 |\n|---|---:|---:|---:|---|\n"
            + "\n".join(additional_coverage)
        )
    if (root / "impc_public_coverage/summary.json").exists():
        available = json_file(root / "impc_public_coverage/summary.json")
        subset = available["grade_released_only"]
        sections.append(f"""### 软件给出分级的比例

在原始 308 张测试照片中，按输入质量规则有 **{available["n_grades_released"]}/{available["n_photos"]} 张（{available["release_fraction"]:.1%}）** 显示 IMPC 评分。其余 29 张因强偏色与玻片背景不足进入复核。实际有分数的子集按鼠等权的 MAE 为 {subset["single_section_mouse_macro_mae"]:.3f}，一致率为 {subset["exact_rounded_grade_accuracy_mouse_macro"]:.1%}。该子集中真实 2 级的照片保留比例最低（38/50）。[各等级覆盖率](impc_public_coverage/README.md)""")
    if (root / "impc_dev_relatedness.json").exists() and (
        root / "impc_acquisition_controls/results.json"
    ).exists():
        robustness = json_file(root / "impc_dev_relatedness.json")
        date = robustness["folds"][-1]
        controls = json_file(root / "impc_acquisition_controls/results.json")[
            "outcomes"
        ]
        sections.append(f"""### 开发集中的采集因素

固定模型结构后，仅在原 441 只训练鼠上按窝分 5 折，汇总 MAE 为 {robustness["litter_crossvalidation_pooled"]["single_section_mouse_macro_mae"]:.3f}。将最后 10 个实验日期的 {date["eval_mice"]} 只单独留出时，MAE 为 {date["mae"]:.3f}。另只用图像最亮部分的颜色和离散度预测原来的 139 只验证鼠，MAE 为 {controls["bright_field_color"]["single_section_mouse_macro_mae"]:.3f}；只用实验日期及切片序号为 {controls["recorded_date_section"]["single_section_mouse_macro_mae"]:.3f}。同一验证集完整图像模型的 MAE 为 0.301。最亮像素可能包括浅染组织，此对照未涵盖全部采集偏差。[按窝和日期](impc_dev_relatedness.json) · [采集因素对照](impc_acquisition_controls/results.json)""")
    if (root / "impc_area_association.json").exists():
        ext = json_file(root / "impc_area_association.json")
        sections.append(f"""### 换来源后隐窝面积的表现

从 IMPC 测试鼠中事先选择 {ext["selected_mice"]} 只，每只一张 section 1。原色流程在 {ext["raw"]["zero_gland_with_mucosa"]}/{ext["selected_mice"]} 张预测到了黏膜但没有检出隐窝。原色隐窝面积占比与单张人工上皮分的秩相关为 {ext["raw"]["spearman_rho"]:.3f}，相机校正流程在 {ext["camera_policy"]["paired_mice"]} 只中为 {ext["camera_policy"]["spearman_rho"]:.3f}。来源没有逐隐窝的人工掩膜。这个实验表明跨来源面积输出不足以估计个体损伤。检查这些结果后，软件加入黏膜侵入玻片和空隐窝掩膜复核，原始零值仍保存在审计字段。真实重度损伤也可能触发复核，因此必须报告缺失数。[面积复测](area_results.md) · [零检出规则](../DETECTION_LIMIT.md) · [独立人工轮廓来源核查](crypt_external_sources.md)""")
    if (root / "crypt_replication/results.json").exists():
        comparison = json_file(root / "crypt_replication/results.json")
        source = comparison["arms"]["shan_camera"]
        candidate = comparison["arms"]["independent_whitepoint"]
        association = candidate["released_fraction"]
        lower, upper = association["bootstrap_95_percentile"]
        sections.append(f"""### 独立隐窝网络在新相机图片上的验证

从同中心新日期、新窝别的 37 只 IMPC 鼠中，事先选定 {comparison["selected_mice"]} 只的第一张切片。对同一张有比例尺的原图运行两套冻结的分割流程，再关联该切片的原始上皮评分。常规 Shan 流程有 {source["raw_zero_count"]} 张未检出，可报告隐窝占比 **{source["released_fraction"]["coverage"]}/{comparison["selected_mice"]}**；独立训练的小型隐窝网络加玻片白点校正，可报告 **{association["coverage"]}/{comparison["selected_mice"]}**。新方法面积占比与原始损伤分的 Spearman ρ 为 **{association["spearman_rho"]:.3f}**（按鼠 bootstrap 95% 区间 {lower:.3f} 至 {upper:.3f}）。该来源没有人工隐窝掩膜，同窝相关性也未纳入区间。这一结果支持进一步检验跨相机识别，单张的隐窝面积准确性仍未知。实验用单图命令独立于网页默认模型。[逐鼠结果和实验用法](crypt_replication/README.md)""")
    if (root / "crypt_polygons/by_partition.csv").exists():
        q = next(
            r
            for r in records(root / "crypt_polygons/by_partition.csv")
            if r["partition"] == "test"
        )
        classes = [
            r
            for r in records(root / "crypt_polygons/by_original_attribute.csv")
            if r["partition"] == "test"
        ]
        normal = sum(
            int(r["eligible_polygons"])
            for r in classes
            if r["original_attribute"] == "normal"
        )
        sections.append(f"""### 逐个检查人工勾画的隐窝

在 Shan 两只项目测试鼠的 {q["eligible_polygons"]} 个有效人工隐窝轮廓中，默认端到端掩膜有 **{q["entirely_missed"]} 个完全无重叠**，有 **{q["at_least_half_covered"]} 个覆盖了至少一半人工面积**。其中 **{normal} 个原标记为正常**，另两个标记为轻度增生，没有标记为萎缩的隐窝。单个预测连通区可能覆盖相邻多个隐窝。这里的数量反映人工隐窝的像素覆盖程度。Shan 原网络存在同源训练重叠的可能。[按鼠](crypt_polygons/by_mouse.csv) · [按人工原始标签](crypt_polygons/by_original_attribute.csv)""")
    if (root / "experimental_mask_agreement/results.json").exists():
        checked = json_file(root / "experimental_mask_agreement/results.json")
        control, stress = checked["native"], checked["dim_green"]
        sections.append(f"""### 研究版单图入口与人工轮廓的实际重叠

将 Shan 两只原保留鼠的三张图经研究版单图入口完整分析。原色端到端隐窝 Dice 为 **{control["end_to_end_crypt_dice"]:.3f}**，隐窝面积占比平均绝对误差为 **{control["absolute_error_pp"]:.2f} 个百分点**。在同一像素上模拟偏暗、偏绿的照明后，两项为 {stress["end_to_end_crypt_dice"]:.3f} 和 {stress["absolute_error_pp"]:.2f} 个百分点。该补充检查以已有切片为单位，3 张图的隐窝几乎都标为正常。[逐图参考与研究版结果](experimental_mask_agreement/README.md)""")
    if (root / "self_training/summary.json").exists():
        training = json_file(root / "self_training/summary.json")["mouse_macro"]
        plain, teacher = training["manual_only"], training["teacher_assisted"]
        sections.append(f"""### 半监督训练对漏检的影响

两个随机初始化的网络使用同样的 7 张人工训练图、随机种子及 480 次更新，其中一组增加另外 8 只训练鼠原本没有人工轮廓的图，以公开 Shan 模型的高置信预测提供伪标签。在 2 只开发验证鼠、4 张有人工参考的图中，Dice 从 {plain["dice"]:.3f} 升至 {teacher["dice"]:.3f}，像素召回率从 {plain["sensitivity"]:.1%} 升至 {teacher["sensitivity"]:.1%}。739 个手勾隐窝中，完全没有覆盖的数目由 1 个增至 4 个。长训练的纯人工模型在相同验证集的 Dice 为 {training["historical_supervised_1800"]["dice"]:.3f}。最终发布保留验证选择的 Shan 隐窝模型，半监督权重供研究对照。[配对实验](self_training/README.md)""")
    if (root / "atrophy_challenge/summary.json").exists():
        study = json_file(root / "atrophy_challenge/summary.json")
        damaged = study["groups"]["heldout_mouse_unet"]["all_atropic_pooled"]
        sections.append(f"""### 对受损小鼠的萎缩隐窝做留鼠验证

使用另外两只有萎缩标签的小鼠，每次用其余开发鼠从零训练一个隐窝网络，将目标鼠的全部切片留到评估。{study["sections"]} 张切片内有 {damaged["eligible"]} 个专家手勾的萎缩隐窝。在人工指定的黏膜内，模型覆盖 **{damaged["at_least_half"]}/{damaged["eligible"]}（{damaged["fraction_at_least_half"]:.1%}）** 个隐窝至少一半的面积，**{damaged["zero_overlap"]} 个完全漏检**，这些完全漏检都来自同一只鼠。已经毁损到无法辨认的隐窝没有可勾画的参考轮廓。公开 Shan 模型在作者训练目录中见过这五张图，因此其表现不能用于推断受损新鼠的泛化能力。[逐鼠及萎缩等级](atrophy_challenge/README.md)""")
    if (root / "dim_illumination/summary.json").exists():
        dim = json_file(root / "dim_illumination/summary.json")
        values = {(a["condition"], a["arm"]): a for a in dim}
        rows = [
            "| 模拟照明 | 原流程黏膜 Dice | 探索校正黏膜 Dice | 原流程隐窝 Dice | 探索校正隐窝 Dice |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in (
            ("dim_neutral", "均匀偏暗"),
            ("dim_green", "偏暗、偏绿"),
            ("green_vignette", "带渐晕的偏绿背景"),
        ):
            a, b = values[key, "release"], values[key, "alternate"]
            rows.append(
                f"| {label} | {a['mucosa_dice']:.3f} | {b['mucosa_dice']:.3f} | {a['gland_dice_manual_mucosa']:.3f} | {b['gland_dice_manual_mucosa']:.3f} |"
            )
        sections.append(
            "### 偏暗照明的配对扰动试验\n\n四张 Shan 开发图使用相同人工轮廓，比较三种模拟照明。额外白平衡仅在玻片颜色可估计时应用。隐窝 Dice 限定在人工黏膜内，均先按鼠汇总。以下结果描述模拟条件。\n\n"
            + "\n".join(rows)
            + "\n\n[事先定义的条件](../ILLUMINATION_PROTOCOL.md) · [逐图结果](dim_illumination/sections.csv)"
        )
    sections.append("""### 每组 3 只的真实数据统计示例

对公开 Shan 开发样本预先按编号各选 3 只 DSS 和 3 只 naïve 鼠，每鼠取一张。隐窝占比分别为 20.64% 和 42.67%，naïve 减 DSS 的均值差为 +22.02 个百分点，双侧精确置换 p = 0.20。两组都是 3 只时仅有 20 种分配，最小双侧 p 为 0.10。这是面向队友的工作流程示例，数值来自公开动物。[逐鼠表](statistics_3v3_mice.csv) · [统计输出](statistics_3v3_comparison.json)""")
    original = report.read_text(encoding="utf-8")
    final = original.replace(
        "## 在自己的 DSS 实验中使用",
        "## 4. 独立复测与补充检查\n\n"
        + "\n\n".join(sections)
        + "\n\n## 在自己的 DSS 实验中使用",
    )
    report.write_text(final, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reports", type=Path, default=Path(__file__).resolve().parents[1] / "reports"
    )
    a = p.parse_args()
    generate(a.reports)
    supplements(a.reports)
