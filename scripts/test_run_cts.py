# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test CTS batch result accounting without a CTS binary or Vulkan driver."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


CASE_ONE = "dEQP-VK.api.smoke.one"
CASE_TWO = "dEQP-VK.api.smoke.two"
FIRST_PASS = f"Test case '{CASE_ONE}'..\n  Pass (Pass)\n"
SECOND_START = f"Test case '{CASE_TWO}'..\n"


class CtsBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).with_name("run_cts.sh")
        # Run the same Python entry point that the shell wrapper passes to python3.
        source = script.read_text(encoding="utf-8").split("<<'PY'\n", 1)[1]
        cls.runner = compile(source.rsplit("\nPY", 1)[0], str(script), "exec")

    def run_cases(self, stdout, returncode=0):
        with tempfile.TemporaryDirectory() as directory:
            caselist = Path(directory) / "cases.txt"
            caselist.write_text(f"{CASE_ONE}\n{CASE_TWO}\n", encoding="utf-8")
            fail_log = Path(directory) / "failures.txt"
            argv = [
                "run_cts.sh", "deqp-vk", directory, "icd.json", "vrooom",
                "1", "", str(caselist), "", "1", "1", "150", "60", "", str(fail_log),
            ]
            result = subprocess.CompletedProcess(["deqp-vk"], returncode, stdout, "")
            status = 0
            with (
                patch.object(sys, "argv", argv),
                patch.object(subprocess, "run", return_value=result),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    exec(self.runner, {})
                except SystemExit as exc:
                    status = exc.code
            return status, fail_log.read_text(encoding="utf-8")

    def test_crash_after_final_case_starts(self):
        status, log = self.run_cases(FIRST_PASS + SECOND_START, returncode=-11)
        self.assertEqual(status, 1)
        self.assertIn(f"[Crash] {CASE_TWO}", log)

    def test_successful_process_missing_a_result(self):
        status, log = self.run_cases(FIRST_PASS)
        self.assertEqual(status, 1)
        self.assertIn(f"[Incomplete] {CASE_TWO}", log)

    def test_repeated_result_cannot_replace_a_requested_case(self):
        status, log = self.run_cases(FIRST_PASS + FIRST_PASS)
        self.assertEqual(status, 1)
        self.assertIn(f"[Incomplete] {CASE_TWO}", log)

    def test_complete_batch_succeeds(self):
        for result in ("Pass", "NotSupported", "CapabilityWarning", "Waiver"):
            with self.subTest(result=result):
                status, log = self.run_cases(FIRST_PASS + SECOND_START + f"  {result} (result)\n")
                self.assertEqual((status, log), (0, ""))

    def test_complete_batch_with_a_reported_failure(self):
        status, log = self.run_cases(FIRST_PASS + SECOND_START + "  DeviceLost (result)\n")
        self.assertEqual(status, 1)
        self.assertIn(f"[DeviceLost] {CASE_TWO}", log)


if __name__ == "__main__":
    unittest.main()
