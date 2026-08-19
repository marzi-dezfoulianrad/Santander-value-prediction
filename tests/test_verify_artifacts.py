from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.verify_artifacts import ArtifactValidationError, require, sha256_file


class ArtifactUtilityTests(unittest.TestCase):
    def test_sha256_file_reads_in_chunks(self) -> None:
        content = b"santander-artifact-check\n" * 100
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.bin"
            path.write_bytes(content)
            self.assertEqual(sha256_file(path, chunk_size=17), hashlib.sha256(content).hexdigest())

    def test_require_raises_validation_error(self) -> None:
        with self.assertRaisesRegex(ArtifactValidationError, "invalid artifact"):
            require(False, "invalid artifact")

    def test_require_accepts_true_condition(self) -> None:
        require(True, "unused")


if __name__ == "__main__":
    unittest.main()
