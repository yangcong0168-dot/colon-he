import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from tools.fetch_weights import fetch


class VerifiedDownload(unittest.TestCase):
    """Exercise integrity checks and concurrent model downloads."""

    def test_failure_retry_and_concurrent_publication(self):
        """Verify retries and competing downloads publish one valid weight
        file.
        """
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / "source.bin"
            payload = b"verified model" * 1024
            source.write_bytes(payload)
            target = root / "weights" / "model.bin"
            sha = hashlib.sha256(payload).hexdigest()
            with self.assertRaises(ValueError):
                fetch(target, source.as_uri(), "0" * 64)
            self.assertEqual(list(target.parent.iterdir()), [])
            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [
                    pool.submit(fetch, target, source.as_uri(), sha)
                    for _ in range(2)
                ]
                for call in calls:
                    call.result()
            with patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("network used"),
            ):
                fetch(target, source.as_uri(), sha)
            self.assertEqual(target.read_bytes(), payload)
            with self.assertRaises(ValueError):
                fetch(target, source.as_uri(), "0" * 64)
            self.assertEqual(list(target.parent.iterdir()), [target])
