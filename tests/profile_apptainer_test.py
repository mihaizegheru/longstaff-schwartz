"""Subprocess integration tests with stand-ins for unavailable cluster tools."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import textwrap
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "profile_apptainer", ROOT / "scripts/profile_apptainer.py")
PROFILING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILING)

# These stand-ins execute as real subprocesses. They exercise command quoting,
# bind-path translation, output collection, binary snapshots, and partial
# failures. They do not claim to validate Apptainer's isolation or the SIF image.
FAKE_TOOL = r'''
#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys

tool = Path(sys.argv[0]).name
args = sys.argv[1:]
home = Path(__file__).resolve().parent
config = json.loads((home / "config.json").read_text())

if tool == "apptainer":
    assert args.pop(0) == "exec"
    bindings = {}
    cwd = None
    while args[0].startswith("--"):
        flag = args.pop(0)
        if flag == "--bind":
            host, guest = args.pop(0).split(":")
            bindings[guest] = host
        elif flag == "--pwd":
            cwd = args.pop(0)
        else:
            assert flag == "--cleanenv", flag
    args.pop(0)  # Image path.
    def translate(value):
        for guest, host in bindings.items():
            value = value.replace(guest, host)
        return value
    env = os.environ.copy()
    env["FAKE_RESULTS"] = bindings["/results"]
    env["PATH"] = str(home) + os.pathsep + env["PATH"]
    result = subprocess.run([translate(arg) for arg in args],
                            cwd=translate(cwd), env=env)
    sys.exit(result.returncode)

if tool == "bazel":
    if "--version" in args:
        print("bazel " + config.get("bazel_version", "8.4.2"))
        sys.exit(0)
    base = Path(os.environ["FAKE_RESULTS"]) / "fake-bazel-bin"
    if "info" in args:
        print("/workspace/execroot" if args[-1] == "execution_root"
              else "/results/fake-bazel-bin")
    else:
        assert "build" in args
        source = home / ("instrumented" if "--config=gprof" in args else "normal")
        backend = args[-1].split(":")[-1]
        destination = base / "implementations" / backend / backend
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source.read_text().replace('BACKEND = "serial"',
                                                           'BACKEND = ' + repr(backend)))
        destination.chmod(0o755)
    sys.exit(0)

if "--version" in args:
    print(tool + " test version")
    sys.exit(0)

if tool == "perf":
    if args[0] == "record":
        if config.get("perf_denied"):
            print("perf_event_paranoid denies access", file=sys.stderr)
            sys.exit(255)
        Path(args[args.index("-o") + 1]).write_bytes(b"fake perf data")
        sys.exit(subprocess.run(args[args.index("--") + 1:]).returncode)
    print("perf function report")
elif tool == "gprof":
    assert all(Path(name).is_file() for name in args[2:])
    print("gprof function report")
elif tool == "valgrind":
    output = next(arg.split("=", 1)[1] for arg in args
                  if arg.startswith("--callgrind-out-file="))
    Path(output).write_text("events: Ir\nsummary: 12345\n")
    program = next(i for i, arg in enumerate(args) if not arg.startswith("--"))
    sys.exit(subprocess.run(args[program:]).returncode)
elif tool == "callgrind_annotate":
    assert Path(args[0]).is_file()
    print("12345 instructions")
else:
    raise AssertionError(tool)
'''

FAKE_PROGRAM = r'''
#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

INSTRUMENTED = REPLACE_INSTRUMENTED
BACKEND = "serial"
if "--help" in sys.argv:
    print("Usage: serial")
else:
    if INSTRUMENTED:
        Path(os.environ["GMON_OUT_PREFIX"] + "." + str(os.getpid())).write_text("gmon")
    print(json.dumps({"backend": BACKEND, "price": 4.45, "mean_ms": 1.0,
                      "instrumented": INSTRUMENTED, "argv": sys.argv[1:]}))
'''


class ApptainerProfilingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lsm profiling ")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.tools = self.directory / "tools"
        self.tools.mkdir()
        self.image = self.directory / "profiling image.sif"
        self.image.touch()
        self.output = self.directory / "results with spaces"
        self.config = self.tools / "config.json"
        self.config.write_text("{}")

        for name in ("apptainer", "bazel", "perf", "gprof", "valgrind", "callgrind_annotate"):
            self.executable(name, FAKE_TOOL)
        self.executable("normal", FAKE_PROGRAM.replace("REPLACE_INSTRUMENTED", "False"))
        self.executable("instrumented", FAKE_PROGRAM.replace("REPLACE_INSTRUMENTED", "True"))

    def executable(self, name, content):
        path = self.tools / name
        path.write_text(textwrap.dedent(content).lstrip())
        path.chmod(0o755)
        return path

    def run_profile(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return PROFILING.main([
                "--image", str(self.image), "--apptainer", str(self.tools / "apptainer"),
                "--output-dir", str(self.output), *arguments,
            ])

    def test_all_stages_and_snapshots_survive_gprof_rebuild(self):
        self.assertEqual(self.run_profile(), 0)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "ok")
        self.assertTrue(all(stage["status"] == "ok" for stage in summary["stages"].values()))
        self.assertFalse(json.loads((self.output / "callgrind/result.json").read_text())["instrumented"])
        self.assertTrue(json.loads((self.output / "gprof/result.json").read_text())["instrumented"])
        self.assertTrue((self.output / "perf/perf.data").is_file())
        self.assertTrue((self.output / "perf/callgraph.txt").is_file())
        self.assertTrue((self.output / "callgrind/report.txt").is_file())
        self.assertEqual(len(list((self.output / "gprof").glob("gmon.*"))), 1)
        self.assertNotEqual(summary["binaries"]["serial"]["sha256"],
                            summary["binaries"]["serial_pg"]["sha256"])

    def test_perf_permission_failure_keeps_other_profilers_and_returns_failure(self):
        self.config.write_text(json.dumps({"perf_denied": True}))
        self.assertEqual(self.run_profile(), 1)
        stages = json.loads((self.output / "summary.json").read_text())["stages"]
        self.assertEqual(stages["perf"]["status"], "failed")
        self.assertIn("perf_event_paranoid", stages["perf"]["error"])
        self.assertEqual(stages["gprof"]["status"], "ok")
        self.assertEqual(stages["callgrind"]["status"], "ok")

    def test_supplied_binaries_need_no_bazel_and_arguments_are_not_shell_code(self):
        marker = self.directory / "must not exist"
        argument = f"100; touch '{marker}'"
        self.assertEqual(self.run_profile(
            "--binary", str(self.tools / "normal"), "--gprof-binary", str(self.tools / "instrumented"),
            "--bazel", "missing-bazel", "--args", "--spot " + json.dumps(argument)), 0)
        result = json.loads((self.output / "plain/result.json").read_text())
        self.assertEqual(result["argv"], ["--spot", argument])
        self.assertFalse(marker.exists())

    def test_wrong_bazel_version_fails_before_profiling(self):
        self.config.write_text(json.dumps({"bazel_version": "no_version"}))
        self.assertEqual(self.run_profile(), 1)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertIn("Bazel 8.4.2", summary["fatal_error"])
        self.assertEqual(summary["stages"], {})

    def test_existing_output_directory_is_not_overwritten(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.run_profile()
        self.assertEqual(marker.read_text(), "keep")

    def test_dry_run_creates_no_files_and_needs_no_container(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = PROFILING.main(["--dry-run", "--output-dir", str(self.output),
                                     "--image", str(self.directory / "missing.sif"),
                                     "--apptainer", "missing-apptainer"])
        self.assertEqual(result, 0)
        self.assertFalse(self.output.exists())

    def test_pthreads_builds_selected_target_and_uses_allocated_threads(self):
        with mock.patch.dict("os.environ", {"SLURM_CPUS_PER_TASK": "8"}):
            self.assertEqual(self.run_profile("--backend", "pthreads"), 0)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["backend"], "pthreads")
        self.assertEqual(summary["threads"], 8)
        self.assertNotIn("gprof", summary["stages"])
        result = json.loads((self.output / "plain/result.json").read_text())
        self.assertEqual(result["backend"], "pthreads")
        self.assertEqual(result["argv"][-2:], ["--threads", "8"])
        self.assertTrue((self.output / "bin/pthreads").is_file())

    def test_callgrind_preserves_the_model_and_only_reduces_the_budget(self):
        parsed = PROFILING.parse_arguments([
            "--backend", "pthreads", "--threads", "3", "--", "--option", "call",
            "--spot", "80", "--steps", "100", "--seed", "9",
            "--training-paths", "50000", "--pricing-paths", "60000", "--iterations", "5",
        ])
        self.assertEqual(parsed.small_args[:8],
                         ["--option", "call", "--spot", "80", "--steps", "100", "--seed", "9"])
        self.assertIn("2000", parsed.small_args)
        self.assertNotIn("50000", parsed.small_args)
        self.assertEqual(parsed.small_args[-2:], ["--threads", "3"])

    def test_multithreaded_gprof_and_oversubscription_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                PROFILING.parse_arguments(["--backend", "pthreads", "--profilers", "gprof"])
            with mock.patch.dict("os.environ", {"SLURM_CPUS_PER_TASK": "2"}):
                with self.assertRaises(SystemExit):
                    PROFILING.parse_arguments(["--backend", "pthreads", "--threads", "4"])

    def test_required_allocation_refuses_login_node_execution(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(PROFILING.ProfileError, "Slurm allocation"):
                self.run_profile("--require-slurm")
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
