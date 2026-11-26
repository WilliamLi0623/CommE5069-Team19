import json
import io
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

CORE = Path(__file__).resolve().parents[1]


class VertexSynthesisTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        sample = {"expected": "uncertain", "evaluator_raw_label": True, "result": "hit",
                  "diagnostic": {"features": {key: "unknown" for key in (
                      "aperture", "grasp", "proximity", "motion", "target"
                  )}}}
        audit = self.root / "synthetic-audit.jsonl"
        audit.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        self.command = [
            sys.executable, "-B", str(CORE / "synthesize.py"), "--training-audit", str(audit),
            "--model", "gemini-4-hydrogen", "--thinking-level", "low", "--max-output-tokens", "1536",
        ]

    def test_prepare_preserves_prompt_and_uses_project_scoped_cloud_route(self):
        path = self.root / "prepared"
        subprocess.run([*self.command, str(path), "--vertex-project", "example-project", "--prepare-only"],
                       check=True, capture_output=True)
        metadata = json.loads((path / "teacher_call.json").read_text())
        payload = json.loads((path / "request.json").read_text())
        self.assertEqual(metadata["endpoint"],
                         "https://aiplatform.googleapis.com/v1/projects/example-project/"
                         "locations/global/publishers/google/models/gemini-4-hydrogen:generateContent")
        self.assertEqual(metadata["provider"], "vertex_ai")
        self.assertEqual(metadata["status"], "prepared")
        self.assertEqual(metadata["request_count"], 0)
        prompt = payload["contents"][0]["parts"][0]["text"]
        self.assertIn('"expected_message": "uncertain"', prompt)
        self.assertEqual(metadata["request_sha256"], hashlib.sha256(prompt.encode()).hexdigest())
        self.assertEqual(payload["generationConfig"]["thinkingConfig"]["thinkingLevel"], "LOW")

    def test_rejects_api_key_file_with_vertex_and_invalid_project(self):
        with TemporaryDirectory() as temp:
            for suffix in (["--vertex-project", "example-project", "--env-file", "test.env"],
                           ["--vertex-project", "../../other"]):
                result = subprocess.run([*self.command, str(Path(temp) / "test"), "--prepare-only", *suffix],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((Path(temp) / "test").exists())

    def test_uses_only_adc_and_validates_response_with_a_single_request(self):
        sys.path.insert(0, str(CORE))
        try:
            import synthesize
        finally:
            sys.path.pop(0)

        reply = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": synthesize.HANDCRAFTED_SOURCE}
        ]}}], "modelVersion": "gemini-4-hydrogen"}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test"
            with (
                patch.object(sys, "argv", [
                    *self.command[2:],
                    str(path), "--vertex-project", "example-project",
                ]),
                patch.dict(os.environ, {"GEMINI_API_KEY": "unused-api-key"}),
                patch.object(synthesize, "vertex_auth_headers",
                             return_value={"authorization": "Bearer example-token"}) as adc,
                patch.object(synthesize, "urlopen",
                             return_value=io.BytesIO(json.dumps(reply).encode())) as transport,
            ):
                synthesize.main()
            adc.assert_called_once()
            transport.assert_called_once()
            request = transport.call_args.args[0]
            self.assertTrue(request.full_url.startswith("https://aiplatform.googleapis.com/"))
            self.assertEqual(request.get_header("Authorization"), "Bearer example-token")
            self.assertIsNone(request.get_header("X-goog-api-key"))
            run_record = (path / "teacher_call.json").read_text()
            self.assertEqual(json.loads(run_record)["request_count"], 1)
            self.assertNotIn("example-token", run_record)
            self.assertTrue((path / "candidate.json").is_file())


if __name__ == "__main__":
    unittest.main()
