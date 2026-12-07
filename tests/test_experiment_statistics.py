import csv
import json
import tempfile
import unittest
from pathlib import Path

from colon_he import experiment_statistics, statistics


class ExportedStatistics(unittest.TestCase):
    """Check the standalone mouse-level statistics export."""

    def test_atomic_publication_preserves_result_bytes_and_conflict(self):
        """Verify atomic output and handling of an existing result
        directory.
        """
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = root / "inputs.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["mouse_id", "group", "result_json"])
                for i in range(6):
                    source = root / f"{i}.json"
                    source.write_text(
                        json.dumps(
                            {
                                "input_sha256": f"{i:064x}",
                                "model_signature": "synthetic",
                                "measurement_status": "available",
                                "scale_source": "provided",
                                "mucosa_area_mm2": 1,
                                "crypt_area_mm2": (i + 1) / 10,
                                "injury": {"score_z": i / 10},
                            }
                        ),
                        encoding="utf-8",
                    )
                    writer.writerow(
                        [str(i), "A" if i < 3 else "B", source.name]
                    )
            expected = statistics.summarize_experiment(
                manifest, root / "original"
            )
            actual = experiment_statistics.summarize_experiment(
                manifest, root / "shared"
            )
            self.assertEqual(expected, actual)
            self.assertEqual(
                actual["two_group_comparison"]["p_two_sided"], 0.1
            )
            for name in ("mice.csv", "comparison.json"):
                self.assertEqual(
                    (root / "original" / name).read_bytes(),
                    (root / "shared" / name).read_bytes(),
                )
            with self.assertRaisesRegex(ValueError, "new output"):
                experiment_statistics.summarize_experiment(
                    manifest, root / "shared"
                )
