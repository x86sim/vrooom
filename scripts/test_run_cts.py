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
SECOND_PASS = SECOND_START + "  Pass (Pass)\n"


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
            summary = io.StringIO()
            with (
                patch.object(sys, "argv", argv),
                patch.object(subprocess, "run", return_value=result),
                contextlib.redirect_stdout(summary),
            ):
                try:
                    exec(self.runner, {})
                except SystemExit as exc:
                    status = exc.code
            return status, fail_log.read_text(encoding="utf-8"), summary.getvalue()

    def summary_row(self, summary, category):
        rows = {}
        for line in summary.splitlines():
            if "|" in line:
                name, *values = (cell.strip() for cell in line.split("|"))
                rows[name] = values
        return dict(zip(rows["Category"], rows[category]))

    def test_crash_after_final_case_starts(self):
        status, log, _ = self.run_cases(FIRST_PASS + SECOND_START, returncode=-11)
        self.assertEqual(status, 1)
        self.assertIn(f"[Crash] {CASE_TWO}", log)

    def test_teardown_signal_after_all_results(self):
        status, log, summary = self.run_cases(FIRST_PASS + SECOND_PASS, returncode=-11)
        self.assertEqual(status, 1)
        self.assertIn("[Crash]", log)
        self.assertIn("after all results", log)
        totals = self.summary_row(summary, "TOTAL")
        self.assertEqual((totals["Pass"], totals["Crash"]), ("2", "1"))

    def test_successful_process_missing_a_result(self):
        status, log, _ = self.run_cases(FIRST_PASS)
        self.assertEqual(status, 1)
        self.assertIn(f"[Incomplete] {CASE_TWO}", log)

    def test_repeated_result_cannot_replace_a_requested_case(self):
        status, log, _ = self.run_cases(FIRST_PASS + FIRST_PASS)
        self.assertEqual(status, 1)
        self.assertIn(f"[Incomplete] {CASE_TWO}", log)

    def test_complete_batch_succeeds(self):
        for result in ("Pass", "NotSupported", "CapabilityWarning", "Waiver"):
            with self.subTest(result=result):
                status, log, _ = self.run_cases(FIRST_PASS + SECOND_START + f"  {result} (result)\n")
                self.assertEqual((status, log), (0, ""))

    def test_waived_and_unsupported_cases_have_separate_counts(self):
        for result, expected in (("Waiver", ("0", "1")), ("NotSupported", ("1", "0"))):
            with self.subTest(result=result):
                status, log, summary = self.run_cases(FIRST_PASS + SECOND_START + f"  {result} (result)\n")
                self.assertEqual((status, log), (0, ""))
                for category in ("api", "TOTAL"):
                    row = self.summary_row(summary, category)
                    self.assertEqual((row.get("NotSup"), row.get("Waived")), expected)
                    self.assertEqual(row["Pass%"], "100.0%")

    def test_complete_batch_with_a_reported_failure(self):
        status, log, _ = self.run_cases(FIRST_PASS + SECOND_START + "  DeviceLost (result)\n", returncode=1)
        self.assertEqual(status, 1)
        self.assertIn(f"[DeviceLost] {CASE_TWO}", log)
        self.assertNotIn("[Crash]", log)

    def test_positive_exit_after_all_passes_flags_teardown_crash(self):
        status, log, summary = self.run_cases(FIRST_PASS + SECOND_PASS, returncode=1)
        self.assertEqual(status, 1)
        self.assertIn("[Crash]", log)
        self.assertIn("rc=1 after all results", log)
        totals = self.summary_row(summary, "TOTAL")
        self.assertEqual((totals["Pass"], totals["Crash"]), ("2", "1"))

    def test_mid_batch_crash_and_timeout_account_for_remaining_cases(self):
        case_three = "dEQP-VK.api.smoke.three"
        with tempfile.TemporaryDirectory() as directory:
            caselist = Path(directory) / "cases.txt"
            caselist.write_text(f"{CASE_ONE}\n{CASE_TWO}\n{case_three}\n", encoding="utf-8")
            fail_log = Path(directory) / "failures.txt"
            argv = [
                "run_cts.sh", "deqp-vk", directory, "icd.json", "vrooom",
                "1", "", str(caselist), "", "1", "1", "150", "60", "", str(fail_log),
            ]
            # 1. Crash on CASE_TWO -> CASE_THREE recorded as Incomplete.
            crash_res = subprocess.CompletedProcess(["deqp-vk"], -11, FIRST_PASS + SECOND_START, "")
            summary = io.StringIO()
            with (
                patch.object(sys, "argv", argv),
                patch.object(subprocess, "run", return_value=crash_res),
                contextlib.redirect_stdout(summary),
            ):
                with self.assertRaises(SystemExit) as cm:
                    exec(self.runner, {})
            self.assertEqual(cm.exception.code, 1)
            log = fail_log.read_text(encoding="utf-8")
            self.assertIn(f"[Crash] {CASE_TWO}", log)
            self.assertIn(f"[Incomplete] {case_three}  skipped after batch crash", log)
            totals = self.summary_row(summary.getvalue(), "TOTAL")
            self.assertEqual((totals["Pass"], totals["Fail"], totals["Crash"]), ("1", "1", "1"))

            # 2. Timeout on CASE_TWO -> CASE_THREE recorded as Incomplete.
            to_exc = subprocess.TimeoutExpired(["deqp-vk"], 60, output=FIRST_PASS + SECOND_START)
            summary2 = io.StringIO()
            with (
                patch.object(sys, "argv", argv),
                patch.object(subprocess, "run", side_effect=to_exc),
                contextlib.redirect_stdout(summary2),
            ):
                with self.assertRaises(SystemExit) as cm2:
                    exec(self.runner, {})
            self.assertEqual(cm2.exception.code, 1)
            log2 = fail_log.read_text(encoding="utf-8")
            self.assertIn(f"[Timeout] {CASE_TWO}", log2)
            self.assertIn(f"[Incomplete] {case_three}  skipped after batch timeout", log2)
            totals2 = self.summary_row(summary2.getvalue(), "TOTAL")
            self.assertEqual((totals2["Pass"], totals2["Fail"], totals2["T/O"]), ("1", "1", "1"))


if __name__ == "__main__":
    unittest.main()
