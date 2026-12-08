"""Check ordinary and cached-form uploads against standalone DSS masks."""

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


def check_upload(client, image, digest, reference_mask, mpp, stale):
    """Check the source identity, downloaded masks, areas and result page."""
    with image.open("rb") as source:
        form = {"image": (source, image.name)}
        if mpp is not None:
            form["mpp"] = str(mpp)
        if stale:
            form["experimental"] = "on"
        run = client.post("/analyze", data=form)
    if run.status_code != 303:
        raise ValueError(
            "Real specimen upload failed: " + run.get_data(as_text=True)
        )
    with client.get(run.location) as page:
        text = page.get_data(as_text=True)
        if (
            page.status_code != 200
            or "<h1>DSS crypt refinement</h1>" not in text
        ):
            raise ValueError(
                "Result page is missing its primary DSS analysis."
            )
        if "research-heading" in text:
            raise ValueError(
                "A second crypt branch appeared on the result page."
            )
    with client.get(run.location + "/experimental/overlay.png") as legacy:
        if legacy.status_code != 404:
            raise ValueError("The new upload generated a legacy overlay.")
    with (
        client.get(run.location + "/results.zip") as package,
        zipfile.ZipFile(io.BytesIO(package.data)) as archive,
    ):
        if set(archive.namelist()) != set(RESULT_FILES):
            raise ValueError("Unexpected files in the primary results ZIP.")
        summary = json.loads(archive.read("summary.json"))
        if (
            summary["input_sha256"] != digest
            or summary["input_name"] != image.name
            or summary.get("crypt_method") != "dss-refined"
        ):
            raise ValueError(
                "The upload source or DSS model identity differs."
            )
        for name, gold in (
            ("crypt_mask.png", reference_mask == 255),
            ("mucosa_mask.png", reference_mask > 0),
        ):
            with Image.open(io.BytesIO(archive.read(name))) as mask:
                np.testing.assert_array_equal(np.asarray(mask) > 0, gold)
        with Image.open(io.BytesIO(archive.read("overlay.png"))) as overlay:
            overlay.verify()
    crypt = int(np.count_nonzero(reference_mask == 255))
    mucosa = int(np.count_nonzero(reference_mask))
    pixel_mm2 = summary["mask_mpp_x"] * summary["mask_mpp_y"] / 1e6
    np.testing.assert_allclose(crypt * pixel_mm2, summary["crypt_area_mm2"])
    np.testing.assert_allclose(mucosa * pixel_mm2, summary["mucosa_area_mm2"])
    return {
        "model_signature": summary["model_signature"],
        "scale_source": summary["scale_source"],
        "crypt_pixels": crypt,
        "mucosa_pixels": mucosa,
        "reported_crypt_area_pct": summary["crypt_area_pct"],
        "injury_grade": (summary.get("impc_epithelial_injury") or {}).get(
            "grade"
        ),
    }


def main(image, known, out, mpp=None):
    """Compare normal and legacy requests against the same DSS reference."""
    source = json.loads(known.read_text(encoding="utf-8"))
    if source.get("crypt_method") != "dss-refined":
        raise ValueError("Provide a standalone DSS refinement reference.")
    with image.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["source"]["sha256"]:
        raise ValueError(
            "The reference and upload have different source files."
        )
    with Image.open(known.with_name("experimental_mask.png")) as mask:
        packed = np.asarray(mask)
    with (
        tempfile.TemporaryDirectory() as folder,
        create_app(folder).test_client() as client,
    ):
        regular = check_upload(client, image, digest, packed, mpp, stale=False)
        stale = check_upload(client, image, digest, packed, mpp, stale=True)
    if regular != stale:
        raise ValueError("A cached model choice changed the primary results.")
    values = {
        "image": image.name,
        "image_sha256": digest,
        "normal_and_cached_form_match": True,
        **regular,
    }
    rendered = json.dumps(values, ensure_ascii=False, indent=2)
    if out:
        out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "reference_json",
        type=Path,
        help="Standalone DSS output JSON alongside experimental_mask.png.",
    )
    parser.add_argument(
        "--mpp", type=float, help="Microscope pixel size in µm."
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    main(args.image, args.reference_json, args.out, args.mpp)
