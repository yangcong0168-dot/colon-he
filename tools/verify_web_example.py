"""Upload the real calibrated IMPC example through Flask and compare with
the saved result.
"""

import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.web import create_app, RESULT_FILES


def test(example):
    """Check the uploaded public case against its saved masks and grade."""
    expected = json.loads(
        (example / "analysis/summary.json").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory() as folder:
        app = create_app(folder)
        app.testing = True
        with (
            app.test_client() as client,
            (example / "impc_ring.jpg").open("rb") as source,
        ):
            response = client.post(
                "/analyze", data={"image": (source, "impc_ring.jpg")}
            )
            if response.status_code != 303:
                raise RuntimeError(response.get_data(as_text=True))
            page = client.get(response.location)
            required_label = (
                "IMPC epithelial injury estimate"
                if expected.get("impc_epithelial_injury", {}).get("grade")
                is not None
                else "Crypt analysis results"
            )
            if page.status_code != 200 or required_label not in page.get_data(
                as_text=True
            ):
                raise RuntimeError(
                    (
                        "Real completed result page did not show the "
                        "original-scale readout."
                    )
                )
            download = client.get(response.location + "/results.zip")
            with zipfile.ZipFile(io.BytesIO(download.data)) as archive:
                if set(archive.namelist()) != set(RESULT_FILES):
                    raise ValueError(
                        "The browser download is missing a result file."
                    )
                s = json.loads(archive.read("summary.json"))
                for key in (
                    "input_sha256",
                    "model_signature",
                    "scale_source",
                    "crypt_component_count",
                    "impc_model_sha256",
                    "measurement_status",
                ):
                    if s[key] != expected[key]:
                        raise ValueError(
                            "Upload and Python disagree on " + key
                        )
                for actual, reference in (
                    (s["crypt_area_pct"], expected["crypt_area_pct"]),
                    (
                        s["impc_epithelial_injury"]["score"],
                        expected["impc_epithelial_injury"]["score"],
                    ),
                ):
                    if reference is None:
                        if actual is not None:
                            raise ValueError(
                                "The web workflow released a withheld result."
                            )
                    else:
                        np.testing.assert_allclose(
                            actual, reference, atol=1e-5, rtol=1e-6
                        )
                if (
                    s["measurement_status"] == "review_mucosa_extent"
                    and "Needs review" not in page.get_data(as_text=True)
                ):
                    raise ValueError(
                        (
                            "Structural failure was not visible on the "
                            "results page."
                        )
                    )
                for name in ("crypt_mask.png", "mucosa_mask.png"):
                    with (
                        Image.open(io.BytesIO(archive.read(name))) as actual,
                        Image.open(example / "analysis" / name) as saved,
                    ):
                        if not np.array_equal(
                            np.asarray(actual), np.asarray(saved)
                        ):
                            raise ValueError(
                                (
                                    "Prediction mask changed in the browser "
                                    "workflow."
                                )
                            )
            print(
                (
                    "Verified real image upload, calibrated inference, exact "
                    "PNG masks, grade, rendered result and ZIP."
                )
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("example", type=Path)
    args = p.parse_args()
    test(args.example)
