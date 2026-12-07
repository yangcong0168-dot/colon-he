# Colon H&E

上传一张小鼠结肠横切 H&E，查看自动黏膜轮廓、隐窝面积及上皮损伤估计。无需手工勾黏膜。本地网页、Python 接口和命令行调用相同的分析函数。实验室使用前请先核对切片叠图和原图像素大小。

可直接上传随包的[有真实评分的示例图](examples/README.md)。主测试 154 只小鼠的上皮损伤分级平均误差为 0.27 分（0–3 分），在实验日期和窝别均独立的另 37 只小鼠中为 0.46 分。Shan 来源人工掩膜上的隐窝面积误差为 2.33 个百分点，来自 2 只小鼠的 3 张图。在另一来源的 16 只鼠中，原模型对 13 张图未检出隐窝。软件会标记空隐窝掩膜和异常黏膜分母，保留原始结果供核对。[测试与适用范围](reports/RESULTS.md)

## 在这台 Windows 电脑上使用

双击 **Start_Colon_HE.cmd**。它使用项目已有的 Python 环境，核对模型权重，然后打开本机网页。选择含一个肠环的彩色图像，点击 **运行分析**。完成后可以下载叠图、两张分割掩膜、连通区域 CSV 和含全部读数的 JSON。

| 输出 | 含义 |
|---|---|
| 黏膜内隐窝面积占比 | 100 × 预测黏膜内隐窝面积 ÷ 预测黏膜面积。折叠、隐窝漏检和黏膜边界误差都可能影响它。 |
| 隐窝与黏膜面积 | 按输入图像校准换算的 mm²。未确认比例尺的结果标为预览。 |
| IMPC 上皮损伤估计 | 从单个肠环估计原研究盲评的上皮分项，连续 0–3 分。展示整数是连续估计的四舍五入值。 |
| Shan 相对损伤等级 | 从一张横切图估计该鼠的平均上皮损伤 z 分数。以 −0.5 和 +0.5 划成较低、中间、较高。 |
| 质量提示 | 标出图像裁到黏膜、低源分辨率、假设校准、无可测黏膜或组织不足。严重破坏的区域也可能被漏检。 |

## Install on a teammate’s computer

The tested setup uses 64-bit Python 3.12. Run the following from the repository root in PowerShell. The initial download retrieves two checksum-verified third-party models. Subsequent local inference works offline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/fetch_weights.py --include-transfer
.\.venv\Scripts\python.exe -m colon_he.web --open
```

The web app listens on `127.0.0.1:8765` and writes each analysis to a new directory in `outputs/`. Set `COLON_HE_OUTPUT` to choose a different directory. PNG, JPEG, single-plane RGB TIFF, and appropriately cropped single-ring slides in SVS/NDPI are supported. Multi-ring slides need a single-ring export. Images below 256 µm on the shorter side or above 48 million pixels at the analysis resolution are rejected. Ordinary print DPI provides no microscope calibration. If the upload lacks optical calibration, the web interface offers a clearly marked 0.5 µm/px preview. Enter the real microscope or export calibration for experimental area measurements.

## Python interface

### 独立隐窝网络的探索性测量

Windows 用户可双击 **Start_Experimental_Crypt.cmd**，或运行 `python tools/experimental_crypt.py IMAGE --mpp MICRONS_PER_PIXEL --out NEW_DIRECTORY`。它单独导出研究掩膜、原图叠图和质控 JSON。普通显微照片必须提供真实像素大小，有 OME 或扫描仪物理标定时可省略 `--mpp`。在另外锁定的 20 只 IMPC 小鼠中，该方法对全部 20 张照片给出了可复核比例，与官方上皮分数的秩相关为 −0.498，按鼠重抽样的 95% 区间为 −0.836 至 −0.030。同批图像中，默认隐窝流程有 19/20 张未检出隐窝。该批照片没有人工勾画的隐窝或黏膜边界，仍需用人工轮廓检验面积估计，也需另行验证能否从面积比例推断单只小鼠的病理分数。 [运行实例、输出解释及两种方法的逐鼠结果](reports/crypt_replication/README.md)

### 默认分析接口

The input module is independent of training, Flask and model weights. It returns an RGB NumPy array with the exact horizontal and vertical pixel sizes of the mask grid.

```python
from colon_he.image_input import load_section
from colon_he.release import analyze

section = load_section("colon_ring.ome.tif")
print(section.rgb.shape, section.mpp_x, section.mpp_y)

# Supply mpp only when it represents this export's actual source pixel size.
result = analyze("colon_ring.png", "outputs/mouse01_ringA", mpp=0.50)
print(result["crypt_area_pct"], result.get("impc_epithelial_injury"))
```

```powershell
python -m colon_he colon_ring.png --mpp 0.50 --out outputs/mouse01_ringA
```

PNG masks are aligned to the physically resampled image. For cross-image mapping use `source_size_px`, `mask_size_px`, `mask_mpp_x` and `mask_mpp_y` from the JSON. The preview places the source on the left and the overlaid prediction on the right. Gold represents predicted crypt pixels inside the teal mucosal boundary. A connected component can contain merged crypts or a fragment.

Strongly tinted microscope illumination can suppress the original network's crypt output. The acquisition adapter estimates the glass color, requires enough stable bright glass and applies a fixed correction to segmentation only. The overlay remains aligned to the original RGB slide. The original area, color evidence and applied gains are preserved in the audit fields. On four paired development sections, a simulated red cast reduced gland Dice to zero; white balancing recovered Dice to 0.886. These images model one illumination change. See [paired development experiment](COLOR_STRESS.md) and [camera settings](CAMERA_POLICY.md).

## Experimental statistics

队友只需要图像输入或统计脚本时，在仓库根目录运行 `python tools/export_team_tools.py teammate_tools`。输出目录包含可以单独使用的 `image_input.py` 与 `experiment_statistics.py`，以及单独的依赖和用法。

Create a CSV with one row per actual section. Include every intended section before examining group differences. A mouse may have repeated sections. Paths are relative to this CSV.

```csv
mouse_id,group,result_json
mouse01,control,outputs/mouse01_ringA/summary.json
mouse01,control,outputs/mouse01_ringB/summary.json
mouse02,KO,outputs/mouse02_ringA/summary.json
```

```powershell
python -m colon_he.experiment_statistics experiment.csv --out experiment_statistics
```

`mice.csv` contains one row per mouse. Crypt coverage pools numerators and denominators within each mouse. A mouse missing a calibrated, measurable section is listed as missing for that primary endpoint. The independent epithelial score can still be summarized for its scored sections. For two groups, `comparison.json` reports mean differences and a two-sided permutation test at the mouse level, including the sign of each contrast. The epithelial comparison is secondary and exploratory. With three independent mice per group there are twenty allocations and the minimum attainable two-sided exact p value is 0.10. The exchangeability assumption depends on the experiment’s allocation, litter and cage structure. [ARRIVE 2.0](https://doi.org/10.1371/journal.pbio.3000411)

## Models

```mermaid
flowchart LR
    A[One transverse H&E] --> B[Microscope calibration]
    B --> C[Mucosa encoder-decoder]
    B --> D[Shan crypt U-Net]
    C --> E[Intersect masks and measure areas]
    D --> E
    A --> F[Illumination correction and multi-scale tissue views]
    F --> G[IMPC section-level epithelial score]
    B --> H[Shan mouse-relative epithelial estimate]
```

Shan’s gland network uses overlapping 512-pixel tiles at 0.5 µm/px. A validation-selected cutoff of 127 on its 0–255 output retained more crypt tissue. A separate small U-Net trained on manual tissue boundaries identifies mucosa on a 3 µm grid. The independent crypt U-Net benchmark was trained from random initialization. The IMPC analysis uses the corresponding numbered section’s epithelial subscore and compares fixed image features, a supervised ordinal head and adaptation of the last convolutional layers. It preserves the study’s fractional scores. Wild-type and mutant animals in the IMPC study underwent DSS challenge. The Shan model compares hand-engineered texture with an image encoder and estimates a digitized **mouse-level** reference.

## Evidence and reproduction

The [combined scored-photo index](manifests/impc_scored_photos.csv) links every eligible section to its native image URL, original epithelial subscore, specimen, section number, pixel digest and locked study role. It covers **1,916 distinct images from 958 mice** over three studies. The primary study used 441/139/154 mice for training/validation/testing. A second study used 37 new mice for date- and litter-independent testing. A third targeted 192 more animals and analyzed 92/32/63 for additional training/validation/testing. Data-quality exclusions were applied to entire animals. [Expanded training study](reports/impc_expansion/README.md) · [Separate test of atrophic crypts](reports/atrophy_challenge/README.md)

在上传页勾选“同时运行探索性隐窝模型”，可用同一张有显微标定的图查看两份叠图和独立的上皮分项。研究版单独启动时会在原图旁的 `Experimental_Crypt_Results` 中创建结果目录，原图位置不可写时可另选位置。青色为黏膜、亮绿色为隐窝。在 3 张以正常隐窝为主、带专家轮廓的 Shan 图上，这个入口的端到端隐窝 Dice 为 0.886，面积占比误差为 3.32 个百分点。[研究版单独启动](Start_Experimental_Crypt.cmd) · [人工轮廓对照](reports/experimental_mask_agreement/README.md)

- Read [held-out results and limits](reports/RESULTS.md) before interpreting a prediction as an experimental finding.
- Compare the [same-center date/litter replication](reports/impc_replication/README.md), [independent-source crypt-area challenge](reports/area_results.md) and [paired self-training experiment](reports/self_training/README.md). Run `python tools/check_report_numbers.py` to cross-check the published measurements directly from the CSV files using the Python standard library.
- The [IMPC image and score manifest](manifests/impc_numbered_sections.csv) lists the original image URL, matching epithelial score, predefined partition and eligibility for each locked photo. [Study characteristics](manifests/impc_split_characteristics.csv) give animal and grade counts. [Shan image manifest](manifests/shan_sections.csv) identifies each archive member and its mouse-level reference interval.
- [Reproduce training and testing](REPRODUCE.md) documents acquisition, fixed partitions, fitting, freeze verification and evaluation.
- [Recipient-side verification](REPRODUCIBILITY_CHECKS.md) records the clean Windows installation, verified model downloads, offline analysis of a public sample and independent execution of the two teammate modules.
- Source methods and data are documented in [Shan data](SHAN_DATA.md), [IMPC protocol](IMPC_PROTOCOL.md), [Shan protocol](PROTOCOL.md), and [third-party materials](THIRD_PARTY.md).
- The original studies use different endpoints. Tables and confidence intervals in this repository identify their source, unit of analysis, sampling rule and reference standard. [CLAIM 2024](https://doi.org/10.1148/ryai.240300)

## Repository layout

| Location | Responsibility |
|---|---|
| `colon_he/image_input.py` | Standalone calibrated image reading |
| `colon_he/release.py`, `analysis.py`, `camera.py`, `pipeline.py` | Public inference, structural and input checks, color-aware quantification and frozen raw reference |
| `colon_he/statistics.py` | Mouse-level aggregation, inference and metrics |
| `colon_he/web.py` | Local upload interface |
| `colon_he/mucosa*.py`, `glands.py`, `crypt_challenger.py` | Segmentation and independent comparison |
| `colon_he/impc.py`, `severity.py`, `transfer.py` | Epithelial-injury estimators |
| `tools/`, `weights/`, `reports/` | Acquisition/training scripts, fitted models and actual results |
| `tests/` | Image calibration, upload, inference and animal-level bookkeeping checks |
