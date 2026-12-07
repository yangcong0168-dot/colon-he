"""Run a calibrated specimen through both paths of the actual upload
interface.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.web import RESULT_FILES, create_app


def download(client, route):
    """Fetch one Flask test-client artifact and require a successful
    response.
    """
    with client.get(route) as response:
        if response.status_code != 200:
            raise ValueError(f"Download failed for {route}.")
        return response.get_data()


def main(image, known, out):
    """Verify both analysis routes on the same calibrated upload and masks."""
    reference = json.loads(known.read_text(encoding="utf-8"))["measurement"]
    with image.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with (
        tempfile.TemporaryDirectory() as folder,
        create_app(folder).test_client() as client,
    ):
        with image.open("rb") as source:
            run = client.post(
                "/analyze",
                data={"image": (source, image.name), "experimental": "on"},
            )
        if run.status_code != 303:
            raise ValueError("Calibrated real specimen upload failed.")
        page = client.get(run.location)
        if (
            page.status_code != 200
            or "Experimental crypt segmentation"
            not in page.get_data(as_text=True)
        ):
            raise ValueError(
                "The completed web case is missing its research results."
            )
        with zipfile.ZipFile(
            io.BytesIO(download(client, run.location + "/results.zip"))
        ) as archive:
            if set(archive.namelist()) != set(RESULT_FILES):
                raise ValueError(
                    (
                        "Primary results ZIP was changed by adding the "
                        "research branch."
                    )
                )
            primary = json.loads(archive.read("summary.json"))
        endpoint = run.location + "/experimental/"
        experimental = json.loads(
            download(client, endpoint + "experimental_result.json")
        )
        if (
            digest != primary["input_sha256"]
            or digest != experimental["source"]["sha256"]
        ):
            raise ValueError("Two paths did not use the same uploaded bytes.")
        if (
            primary["input_name"] != image.name
            or experimental["source"]["image_name"] != image.name
        ):
            raise ValueError("Original upload filename was not retained.")
        delivered = experimental["measurement"]
        for k in (
            "crypt_pixels",
            "mucosa_pixels",
            "research_fraction_after_qc",
        ):
            if delivered[k] != reference[k]:
                raise ValueError(
                    "Frozen reference and web research estimates differ: " + k
                )
        with Image.open(
            io.BytesIO(download(client, endpoint + "experimental_mask.png"))
        ) as mask_file:
            mask = np.asarray(mask_file)
        if (
            np.count_nonzero(mask == 255) != delivered["crypt_pixels"]
            or np.count_nonzero(mask > 0) != delivered["mucosa_pixels"]
        ):
            raise ValueError(
                "Downloaded mask and reported pixel counts differ."
            )
        with Image.open(
            io.BytesIO(download(client, endpoint + "overlay.png"))
        ) as overlay:
            overlay.verify()
        checked = {
            "input_name": image.name,
            "upload_sha256": digest,
            "scale_source": primary["scale_source"],
            "default_model_signature": primary["model_signature"],
            "primary_crypt_area_pct": primary["crypt_area_pct"],
            "primary_grade": primary["impc_epithelial_injury"]["grade"],
            "primary_epithelial_score": primary["impc_epithelial_injury"][
                "score"
            ],
            "research_crypt_pixels": delivered["crypt_pixels"],
            "research_mucosa_pixels": delivered["mucosa_pixels"],
            "research_pct": 100 * delivered["research_fraction_after_qc"],
            "primary_zip_files": len(RESULT_FILES),
        }
    rendered = json.dumps(checked, ensure_ascii=False, indent=2)
    if out:
        out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "reference_json",
        type=Path,
        help="Independent research result on the same decoded pixels.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    main(args.image, args.reference_json, args.out)
