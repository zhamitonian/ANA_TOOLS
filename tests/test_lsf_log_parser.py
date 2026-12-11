import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bin/lsf_log_parser"))


class LSFRetryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write_log(self, name, job_id, time, result):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"Subject: Job {job_id}: analysis\n"
            f"Job was submitted from host <cw01> at {time}\n"
            "Job was executed in queue <s>\n"
            "# LSBATCH: User input\nbasf2 analysis.py data belle1 input output.root\n"
            "------------------------------------------------------------\n"
            f"{result}\nThe output (if any) follows:\n"
        )
        return path

    def scan(self, all_attempts=False):
        parser = MODULE["LSFLogParser"]()
        with contextlib.redirect_stdout(io.StringIO()):
            parser.scan_log_dir(str(self.root), all_attempts=all_attempts)
        return parser

    def test_latest_submission_wins_even_with_lower_job_id_and_older_mtime(self):
        self.write_log("job.log", 200, "Thu Dec 10 21:00:00 2026",
                       "Exited with exit code 1.")
        latest = self.write_log("job.retry.20261210_210100.100.log", 100,
                                "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        os.utime(latest, (1, 1))
        parser = self.scan()
        self.assertEqual(len(parser.log_infos), 1)
        self.assertEqual(parser.log_infos[0]["status"], "Success")
        self.assertEqual(parser.log_infos[0]["path"], str(latest))
        self.assertEqual(parser.log_infos[0]["attempt_count"], 2)
        self.assertEqual(len(self.scan(all_attempts=True).log_infos), 2)

    def test_only_selected_attempt_is_fully_parsed(self):
        self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026",
                       "Exited with exit code 1.")
        latest = self.write_log("job.retry.20261210_210100.2.log", 2,
                                "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        parser = MODULE["LSFLogParser"]()
        with patch.object(parser, "par_log_file", wraps=parser.par_log_file) as parse, \
                contextlib.redirect_stdout(io.StringIO()):
            parser.scan_log_dir(str(self.root))
        parse.assert_called_once_with(str(latest))

    def test_multiple_retries_latest_failure_and_clean_retry_filename(self):
        self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026", "Successfully completed.")
        self.write_log("job.retry.20261210_210100.2.log", 2,
                       "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        self.write_log("job.retry.20261210_210100.2.retry.20261210_210200.3.log", 3,
                       "Thu Dec 10 21:02:00 2026", "Exited with exit code 137.")
        parser = self.scan()
        job = parser.log_infos[0]
        self.assertEqual(job["exit_code"], 137)
        parser.reconstruct_bsub_command(job, "20261211_100000")
        self.assertIn("job.retry.20261211_100000.%J.log", job["bsub_command"])
        self.assertNotIn("210100", job["bsub_command"])

    def test_latest_incomplete_does_not_restore_old_failure(self):
        self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026",
                       "Exited with exit code 1.")
        (self.root / "job.retry.20261210_210100.2.log").write_text("")
        self.assertEqual(self.scan().log_infos[0]["status"], "Unknown")

    def test_equal_time_uses_job_id_and_directories_stay_separate(self):
        for name, job_id, result in [
            ("a/job.log", 1, "Exited with exit code 1."),
            ("a/job.retry.20261210_210000.2.log", 2, "Successfully completed."),
            ("b/job.log", 3, "Exited with exit code 1."),
        ]:
            self.write_log(name, job_id, "Thu Dec 10 21:00:00 2026", result)
        self.assertEqual(sorted(job["status"] for job in self.scan().log_infos),
                         ["Failed", "Success"])

    def test_ambiguous_order_reports_error(self):
        (self.root / "job.log").write_text("")
        self.write_log("job.retry.20261210_210100.2.log", 2,
                       "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        self.assertEqual(self.scan().log_infos[0]["status_source"],
                         "attempt_selection_error")

    def test_unreadable_latest_is_not_replaced(self):
        self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026",
                       "Exited with exit code 1.")
        path = self.write_log("job.retry.20261210_210100.2.log", 2,
                              "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        original_open = open

        def read_file(filename, *args, **kwargs):
            if str(filename) == str(path):
                raise PermissionError("test unreadable retry")
            return original_open(filename, *args, **kwargs)

        with patch("builtins.open", side_effect=read_file):
            self.assertEqual(self.scan().log_infos[0]["status"], "Error")

    def test_cli_filters_after_selection_and_clears_stale_script(self):
        self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026",
                       "Exited with exit code 1.")
        self.write_log("job.retry.20261210_210100.2.log", 2,
                       "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        output = self.root / "status.json"
        retry = self.root / "resubmit.sh"
        retry.write_text("bsub stale-command\n")
        argv = ["lsf_log_parser", str(self.root), "--exit-code", "1",
                "--output", str(output), "--resubmit", str(retry)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(MODULE["main"](), 0)
        self.assertEqual(json.loads(output.read_text()), [])
        self.assertNotIn("bsub ", retry.read_text())

    def test_cli_cannot_overwrite_superseded_input(self):
        original = self.write_log("job.log", 1, "Thu Dec 10 21:00:00 2026",
                                  "Exited with exit code 1.")
        self.write_log("job.retry.20261210_210100.2.log", 2,
                       "Thu Dec 10 21:01:00 2026", "Successfully completed.")
        content = original.read_text()
        with patch.object(sys, "argv", [
                "lsf_log_parser", str(self.root), "--resubmit", str(original)
        ]), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            MODULE["main"]()
        self.assertEqual(original.read_text(), content)


if __name__ == "__main__":
    unittest.main()
