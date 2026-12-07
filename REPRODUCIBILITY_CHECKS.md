# Recipient-side checks

The final interface accepts a single calibrated upload for the primary readout and an optional independent crypt mask. The integrated version passed 30 automated tests. Its distribution manifest identifies 46 runtime files including both launchers and both segmentation implementations. Run `python tools/verify_release.py --require-downloaded` after fetching the two external weights. [Runtime checksums](weights/runtime_manifest.json) · [Combined-upload verification](tools/verify_combined_upload.py)

The English release translates the interface, report text, and descriptive score labels. Use the current runtime manifest to verify this distribution. The study freeze files record the source and model checksums at the time each study was locked. For comparison, the first published GitHub snapshot contains the interface and documentation as they appeared before translation. [Pre-translation source snapshot](https://github.com/yangcong0168-dot/colon-he/tree/bfcc20bb5c18c410e97535ff772cb01b38a1f08b)

Checked on 7 December 2026 using 64-bit Windows and CPython 3.12.16. We assembled a separate source tree from Git's tracked and nonignored project files. This excluded the working environment, local caches, raw cohorts and the two third-party model binaries. The test used a new virtual environment with no system site packages.

| Check | Observed result |
|---|---|
| Clean installation | Installing `requirements-research.txt` also installed all ten inference pins from `requirements.txt`. TensorFlow 2.20.0, Keras 3.15.1, SciPy 1.18.1, OpenSlide Python 1.4.7 and native OpenSlide 4.0.1.2 installed successfully. `pip check` reported zero conflicts. |
| Official weights | Fresh downloads from OSF and TensorFlow yielded 94,574,136 and 4,334,752 bytes. Their SHA-256 values are `a5d2bec8c874501e136cd6ca0c2773be5680781fba50a837e8b1c420360243a3` and `002803a73df2ab65425267ee2082d1ec213b6aa9716f19ac1a1ed5361239c5f6`. Both downloads were repeated into separate directories. After the file-publication fix, both files had the same inherited Windows access rules as adjacent weights. A second invocation with network access disabled reused the verified binaries. [Downloader](tools/fetch_weights.py) |
| Frozen inference | `python tools/freeze.py --verify` passed in the copy. With public network reads disabled, the low-injury sample produced an IMPC score of 0 and a crypt area fraction of 14.2641319%. The model signature and fraction matched the accompanying result. The copied installation produced the five expected result files. [Example](examples/impc_low/analysis/summary.json) |
| Optical pilot inputs | A clean download recovered all six out-of-panel pilot JPEGs from the BioImage Archive and verified each original SHA-256, totalling 12,765,381 bytes. These inputs support the camera-color experiment and duplicate checking for the independent replication. [Pinned pilot list](manifests/impc_optical_pilots.csv) |
| Sample selection | With the downloaded primary study inventory, an independent rerun selected the same 37 replication mice and produced the same cohort-lock SHA-256 (`f903ae8404df03896867aef4e8931ca75a32f1d17c622d7f59360a67ffc913fe`). The 21-mouse area sampling CSV also matched byte for byte. The six-mouse example generated its selection and input manifest before any inference. |
| Standalone team modules | We extracted the actual four-file team ZIP to another directory and ran it with the fresh interpreter in isolated mode. The image reader returned a 540 × 660 RGB array at 0.5 µm/px. Neither standalone module imported the project package, Flask or TensorFlow. A synthetic 3-versus-3 test produced a 30-percentage-point difference, 20 exact allocations and a two-sided P of 0.10. Both output files matched the frozen statistics byte for byte and inherited the ordinary destination permissions. [Exporter](tools/export_team_tools.py) · [Public statistics entry point](colon_he/experiment_statistics.py) |
| Automated checks | The Windows installation passed all 28 tests then present, including failed downloads, concurrent publication, camera/quality cases, standalone statistics outputs, the web detail viewer and combined color/field-size review. The Linux CI configuration now declares both OpenSlide packages used by the large-slide header test. |

## Replicating the check

On a new machine install the dependencies from the repository root, run `python tools/fetch_weights.py --include-transfer`, then run `python tools/freeze.py --verify` and `python -m unittest discover -s tests -v`. The public CLI command below uses the calibration supplied with the example. For the full cohort and independent replication, see the [research instructions](REPRODUCE.md).

```powershell
python -m colon_he examples/impc_low/impc_ring.jpg --mpp 0.584795321637427 --out outputs/recipient-check
python tools/export_team_tools.py teammate_tools
```

This was a fresh Windows environment on the original host. The GPU path, a second physical machine and a live GitHub-hosted Linux CI run were outside this check. The byte-level cohort replay verified sample membership. We did not retrain all neural networks during this installation audit. Upstream data revisions and differing hardware may affect a new fit. Native cutouts and study-facing model assets have source-specific attribution. The source tree reviewed here did not include a project-wide software license. [Third-party materials](THIRD_PARTY.md)
