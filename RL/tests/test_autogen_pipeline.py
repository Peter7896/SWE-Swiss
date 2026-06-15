import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class AutogenPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="swe_swiss_rl_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_builds_rollout_and_reward_manifest(self):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "autogen_pipeline.py"),
                "--instances",
                str(FIXTURES / "instances.jsonl"),
                "--patches",
                str(FIXTURES / "patches.jsonl"),
                "--regression",
                str(FIXTURES / "regression.jsonl"),
                "--reproduction",
                str(FIXTURES / "reproduction.jsonl"),
                "--out-dir",
                str(self.tmpdir),
                "--deduplicate",
                "--min-score",
                "1",
            ],
            check=True,
            cwd=ROOT.parents[0],
        )

        rollouts = self._read_jsonl(self.tmpdir / "rollouts.jsonl")
        manifest = self._read_jsonl(self.tmpdir / "reward_manifest.jsonl")
        summary = json.loads((self.tmpdir / "dataset_summary.json").read_text())

        self.assertEqual(len(rollouts), 1)
        self.assertEqual(len(manifest), 1)
        self.assertEqual(summary["candidate_patches"], 1)
        self.assertEqual(summary["instances"], 1)
        self.assertEqual(rollouts[0]["ability"], "repair")
        self.assertEqual(rollouts[0]["reward_model"]["style"], "rule")
        self.assertGreater(rollouts[0]["reward_model"]["score"], 0)
        self.assertTrue(manifest[0]["reproduction_passed"])
        self.assertEqual(manifest[0]["regression_failures"], [])

    @staticmethod
    def _read_jsonl(path):
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]


if __name__ == "__main__":
    unittest.main()
