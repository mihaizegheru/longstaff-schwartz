"""Tests for resource selection and Slurm submission without a cluster account."""

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import profile_cluster as CLUSTER


class ClusterProfilingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lsm cluster ")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.job = self.directory / "job with spaces"
        self.image = self.directory / "image with spaces.sif"
        self.image.touch()
        self.sbatch = self.directory / "sbatch"
        self.sbatch.write_text("#!/bin/sh\nprintf '81234;upb\\n'\n")
        self.sbatch.chmod(0o755)

    def arguments(self, *extra):
        return ["--image", str(self.image), "--sbatch", str(self.sbatch),
                "--job-dir", str(self.job), *extra]

    def test_submission_records_job_id_resources_and_safe_batch_script(self):
        args = self.arguments("--backend", "pthreads", "--cpus-per-task", "8",
                              "--partition", "haswell", "--mem", "8G", "--time", "00:08:00",
                              "--account", "asc", "--hint", "nomultithread",
                              "--", "--training-paths", "10000", "--steps", "50")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(CLUSTER.main(args), 0)
        metadata = json.loads((self.job / "submission.json").read_text())
        self.assertEqual(metadata["job_id"], "81234")
        self.assertEqual(metadata["resources"]["cpus_per_task"], 8)
        self.assertEqual(metadata["resources"]["mem"], "8G")
        self.assertIn("--ntasks=1", metadata["sbatch_command"])
        self.assertIn("--hint=nomultithread", metadata["sbatch_command"])
        self.assertEqual(metadata["program_args"][-2:], ["--threads", "8"])
        self.assertFalse((self.job / "results").exists())  # Submission does not run workloads.
        script = self.job / "job.sbatch"
        subprocess.run(["bash", "-n", str(script)], check=True)
        execution = next(line for line in script.read_text().splitlines() if line.startswith("exec "))
        command = shlex.split(execution)[1:]
        self.assertEqual(command[0], "srun")
        self.assertIn("--cpu-bind=cores", command)
        self.assertIn("--require-slurm", command)
        self.assertIn(str(self.image), command)
        self.assertFalse(any(path.name == "summary.json" for path in self.job.rglob("*")))

    def test_thread_count_infers_cpu_request_and_can_be_explicit(self):
        inferred = CLUSTER.parse_arguments(self.arguments(
            "--backend", "pthreads", "--", "--threads", "6"))
        self.assertEqual(inferred.cpus_per_task, 6)
        self.assertEqual(inferred.threads, 6)
        with mock.patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
            planned = CLUSTER.parse_arguments(self.arguments(
                "--backend", "pthreads", "--cpus-per-task", "8", "--threads", "4"))
        self.assertEqual(planned.cpus_per_task, 8)
        self.assertEqual(planned.threads, 4)

    def test_invalid_thread_requests_are_rejected_without_files(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for arguments in (["--backend", "pthreads", "--cpus-per-task", "2", "--threads", "4"],
                              ["--backend", "serial", "--threads", "2"],
                              ["--backend", "pthreads", "--cpus-per-task", "0"],
                              ["--backend", "pthreads", "--mem", "bad"]):
                with self.assertRaises(SystemExit):
                    CLUSTER.parse_arguments(self.arguments(*arguments))
        self.assertFalse(self.job.exists())

    def test_default_is_single_cpu_and_callgrind(self):
        args = CLUSTER.parse_arguments(self.arguments())
        self.assertEqual(args.backend, "serial")
        self.assertEqual(args.cpus_per_task, 1)
        self.assertEqual(args.profilers, ["callgrind"])

    def test_dry_run_needs_no_tools_or_image_and_does_not_create_files(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = CLUSTER.main(["--dry-run", "--job-dir", str(self.job),
                                   "--sbatch", "missing-sbatch", "--image", "/missing.sif"])
        self.assertEqual(result, 0)
        self.assertIn("DRY RUN", output.getvalue())
        self.assertFalse(self.job.exists())

    def test_submission_failure_is_recorded(self):
        self.sbatch.write_text("#!/bin/sh\necho 'Invalid partition' >&2\nexit 1\n")
        with self.assertRaisesRegex(CLUSTER.ProfileError, "Invalid partition"):
            CLUSTER.main(self.arguments())
        metadata = json.loads((self.job / "submission.json").read_text())
        self.assertEqual(metadata["status"], "submission_failed")
        self.assertTrue((self.job / "job.sbatch").is_file())

    def test_module_and_workload_are_quoted_as_arguments(self):
        args = CLUSTER.parse_arguments(self.arguments(
            "--module", "tools/test; touch /tmp/never",
            "--", "--spot", "100; touch /tmp/never"))
        script = CLUSTER.batch_script(args)
        module = next(line for line in script.splitlines() if line.startswith("module load "))
        self.assertEqual(shlex.split(module), ["module", "load", "tools/test; touch /tmp/never"])
        self.assertIn("100; touch /tmp/never", CLUSTER.runner_command(args))


if __name__ == "__main__":
    unittest.main()
