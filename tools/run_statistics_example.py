"""Reproduce a prospectively selected, six-mouse Shan development-data workflow example."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

PROTOCOL = """# 三只对三只小鼠的统计流程示例

样本来自 Shan 等人发表的结肠 H&E 图像，分组来自原论文图 9b。此示例展示统计流程，使用模型开发队列中的公开动物。

在运行推理前固定选择规则。仅纳入 Shan 训练或验证分区中图 9b 标为 `DSS` 或 `naive` 的动物。按原始鼠号字典序排列，每组取前 3 只。每只鼠的原始切片标识（含 a、b 前缀）按字典序排列，使用第一张已归档并可读的唯一切片。DSS 加柳氮磺吡啶组另属干预组，排除。选择时只使用分组、动物编号、切片编号和原图可用性。任何图像质量或分数缺失都保留在结果中，动物和切片均不替换。

主要指标是每只鼠的隐窝面积占黏膜面积百分比。使用原始标定、仅计算质量检查通过的面积。每只小鼠为一个独立单位。统计模块按组名排序，用第二组减第一组，所以这里差值方向是 naïve 减 DSS，单位为百分点。两侧置换检验固定组大小，并假设零假设下独立小鼠的组标签可交换。每组 3 只时共 20 种分配。若六只均有结果，两侧检验最小可能 P 值为 0.10。另列软件实际放行的 IMPC 上皮评分与组差。所选样本属于公开开发队列，结果用于流程演示，不能代表用户自己的基因型效应。

原始来源参见 [Shan 等人](https://doi.org/10.1371/journal.pone.0252429) 和 [分组图 9](https://doi.org/10.1371/journal.pone.0252429.g009)。`selected_sections.csv` 固定原图、校准和 SHA-256。`manifest.csv` 可交给统计模块，相对结果路径指向各切片经过质控的 JSON。
"""


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose(data):
    # Only original treatment designations are read into the selector.
    groups = {}
    for part in ("train", "val"):
        for r in read(data / f"figure9_labels_{part}.csv"):
            if r["split"] != part or r["mouse_id"] in groups:
                raise ValueError("Inconsistent Shan development assignment.")
            groups[r["mouse_id"]] = r["group_figure9b"]
    sections = read(data / "cohort_manifest.csv")
    selected = []
    for group in ("DSS", "naive"):
        mice = sorted(m for m, g in groups.items() if g == group)[:3]
        if len(mice) != 3:
            raise ValueError(f"Fewer than three development mice have group {group}.")
        for mouse in mice:
            candidates = [
                r
                for r in sections
                if r["mouse_id"] == mouse
                and r["split"] in ("train", "val")
                and not r["duplicate_of"]
                and (data / r["image"]).is_file()
            ]
            if not candidates:
                raise ValueError(f"No archived section for preselected mouse {mouse}.")
            r = min(
                candidates,
                key=lambda v: v["sample_id"],
            )
            if (
                hashlib.sha256((data / r["image"]).read_bytes()).hexdigest()
                != r["image_sha256"]
            ):
                raise ValueError(
                    f"Original source checksum differs for {r['sample_id']}."
                )
            selected.append(
                {
                    "mouse_id": mouse,
                    "group": group,
                    "sample_id": r["sample_id"],
                    "split": r["split"],
                    **{
                        k: r[k]
                        for k in (
                            "image",
                            "source_member",
                            "mpp_x",
                            "mpp_y",
                            "image_sha256",
                        )
                    },
                }
            )
    return selected


def manifest(rows):
    return [
        {
            "mouse_id": r["mouse_id"],
            "group": r["group"],
            "result_json": f"analysis/sections/{r['sample_id']}/summary.json",
        }
        for r in rows
    ]


def preselect(data, out):
    selected = choose(data)
    if out.exists():
        if read(out / "selected_sections.csv") != selected or read(
            out / "manifest.csv"
        ) != manifest(selected):
            raise ValueError(
                "Existing example selection differs. Choose a fresh output location."
            )
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".statistics-selection-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        (stage / "README.md").write_text(PROTOCOL, encoding="utf-8")
        write(stage / "selected_sections.csv", selected)
        write(stage / "manifest.csv", manifest(selected))
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def write_overview(out):
    folder = out / "analysis" / "statistics"
    result = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    lines = [
        "# 公开小鼠结肠 H&E 的三对三统计示例",
        "",
        (
            "每组事先选定 3 只小鼠，每只 1 张切片。下表使用通过相应质控的动物。"
            "面积百分比是先按鼠计算再取组均值，IMPC 分是软件估计的上皮损伤分。"
        ),
        "",
        "| 图 9b 原组别 | 有效面积小鼠数 | 平均隐窝面积占黏膜百分比 | 有效 IMPC 小鼠数 | 平均 IMPC 分（0–3） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in ("DSS", "naive"):
        area = result["groups"].get(group, {})
        grade = result.get("impc_epithelial_score_groups", {}).get(group, {})
        percent = f"{area['mean_pct']:.2f}%" if area else "—"
        score = f"{grade['mean_score_0_3']:.3f}" if grade else "—"
        lines.append(
            f"| {group} | {area.get('n_mice', 0)} | {percent} | {grade.get('n_mice', 0)} | {score} |"
        )
    if primary := result.get("two_group_comparison"):
        lines += [
            "",
            (
                f"隐窝面积占比的均值差（naïve 减 DSS）为 {primary['percentage_points']:+.2f} 个百分点。"
                f"两侧精确置换 P = {primary['p_two_sided']:.3f}，共 {primary['assignments']} 种分配。"
            ),
        ]
    if secondary := result.get("secondary_epithelial_score_comparison"):
        lines += [
            "",
            (
                f"探索性 IMPC 上皮分均值差（naïve 减 DSS）为 {secondary['mean_score_difference']:+.3f} 分。"
                f"两侧置换 P = {secondary['p_two_sided_exploratory']:.3f}。"
            ),
        ]
    lines += [
        "",
        "此例来自 Shan 开发队列。按编号选择的六只小鼠用于演示工作流程，数值仅描述所选公开样本。",
        "",
        (
            "[各鼠结果](analysis/statistics/mice.csv) · [统计输出](analysis/statistics/comparison.json) · "
            "[输入清单](manifest.csv) · [预先确定的选择规则](README.md)"
        ),
        "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def run(data, out, weights, reports):
    selected = choose(data)
    if read(out / "selected_sections.csv") != selected or read(
        out / "manifest.csv"
    ) != manifest(selected):
        raise ValueError("Run preselect first and preserve the selection and manifest.")
    freeze = json.loads((weights / "impc_freeze.json").read_text(encoding="utf-8"))
    if (
        hashlib.sha256((weights / "impc_injury.json").read_bytes()).hexdigest()
        != freeze["model_sha256"]
    ):
        raise ValueError("IMPC weights differ from the frozen release.")
    if (out / "analysis").exists():
        raise ValueError("The six-mouse analysis has already been published.")
    from colon_he.release import _copy_contents, analyze
    from colon_he.statistics import summarize_experiment

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write(stage / "manifest.csv", manifest(selected))
        for r in selected:
            analyze(
                data / r["image"],
                stage / "analysis" / "sections" / r["sample_id"],
                mpp=(float(r["mpp_x"]), float(r["mpp_y"])),
                weights=weights,
                display_name=r["sample_id"],
            )
        summarize_experiment(stage / "manifest.csv", stage / "analysis" / "statistics")
        public = out / f".statistics-release-{uuid.uuid4().hex}"
        public.mkdir()
        try:
            _copy_contents(stage / "analysis", public)
            public.rename(out / "analysis")
        finally:
            if public.exists():
                shutil.rmtree(public)
    reports.mkdir(parents=True, exist_ok=True)
    for src, dest in (
        ("mice.csv", "statistics_3v3_mice.csv"),
        ("comparison.json", "statistics_3v3_comparison.json"),
    ):
        source = out / "analysis" / "statistics" / src
        target = reports / dest
        if target.is_file() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(
                f"A different published example already exists at {target}."
            )
        if not target.is_file():
            shutil.copyfile(source, target)
    write_overview(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preselect", "run"))
    cli.add_argument("--data", type=Path, required=True, help="Shan data directory")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", type=Path, default=PROJECT / "weights")
    cli.add_argument("--reports", type=Path, default=PROJECT / "reports")
    a = cli.parse_args()
    if a.phase == "preselect":
        preselect(a.data, a.out)
    else:
        run(a.data, a.out, a.weights, a.reports)


if __name__ == "__main__":
    main()
