"""Download Shan's official HDF5 from OSF, with an integrity check."""

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import ROOT, WEIGHT_SHA256

OSF_URL = (
    "https://files.osf.io/v1/resources/s93hw/providers/osfstorage/"
    "5fac255880ff8e000b8d8c98"
)
IMAGENET_URL = (
    "https://storage.googleapis.com/tensorflow/"
    "keras-applications/mobilenet_v3/"
    "weights_mobilenet_v3_small_224_1.0_float_no_top_v2.h5"
)
IMAGENET_SHA = (
    "002803a73df2ab65425267ee2082d1ec213b6aa9716f19ac1a1ed5361239c5f6"
)


def fetch(destination, url=OSF_URL, expected=WEIGHT_SHA256):
    """Verify the weights before publishing the download atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    def valid(path):
        """Compare the model's SHA-256 with the expected digest."""
        with path.open("rb") as stream:
            return (
                hashlib.file_digest(stream, "sha256").hexdigest() == expected
            )

    if destination.exists():
        if valid(destination):
            return
        raise ValueError(
            (
                f"{destination} contains a different file; choose a new "
                "destination."
            )
        )
    # Create the file inside the real weights folder. An ordinary Windows move
    # preserves the original ACL, including a TemporaryDirectory's owner-only
    # ACL.
    target = (
        destination.parent / f".{destination.name}.{uuid.uuid4().hex}.part"
    )
    try:
        with (
            target.open("xb") as sink,
            urllib.request.urlopen(url, timeout=90) as source,
        ):
            shutil.copyfileobj(source, sink)
        if not valid(target):
            raise ValueError(
                "Downloaded file does not match the authors' weight checksum."
            )
        try:
            if os.name == "nt":
                target.rename(
                    destination
                )  # Windows rename refuses an existing target.
            else:
                os.link(target, destination)
        except FileExistsError:
            if not valid(destination):
                raise ValueError(
                    f"{destination} was created with unexpected content."
                )
    finally:
        target.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "weights" / "gland_unet.hdf5"
    )
    parser.add_argument(
        "--include-transfer",
        action="store_true",
        help=(
            "Also fetch the fixed ImageNet encoder for grade model "
            "training or inference."
        ),
    )
    args = parser.parse_args()
    fetch(args.out)
    print(f"Verified {args.out}")
    if args.include_transfer:
        target = args.out.parent / "mobilenet_v3_small_imagenet.h5"
        fetch(target, IMAGENET_URL, IMAGENET_SHA)
        print(f"Verified {target}")
