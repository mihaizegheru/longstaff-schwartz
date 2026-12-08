#!/usr/bin/env python3
"""Profile a shared-memory CPU backend inside an Apptainer compute-node job."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = (
    "/export/home/acs/prof/stefan_dan.ciocirlan/TMP/DO_NOT_DELETE_IMGS/"
    "app-perf-valgrind-profiling.sif"
)
DEFAULT_ARGS = (
    "--training-paths 100000 --pricing-paths 100000 "
    "--steps 50 --iterations 5 --seed 42"
)

# /usr/bin/perf can be a wrapper requiring the host kernel's tools package.
# Probe usable executables inside the image instead of selecting that wrapper
# or blindly assuming the first versioned directory works.
FIND_PERF = r"""
candidate=$(command -v perf 2>/dev/null || true)
if [ -n "$candidate" ] && "$candidate" --version >/dev/null 2>&1; then
    printf '%s\n' "$candidate"
    exit 0
fi
for candidate in /usr/lib/linux-tools/"$(uname -r)"/perf /usr/lib/linux-tools/*/perf; do
    if [ -x "$candidate" ] && "$candidate" --version >/dev/null 2>&1; then
        printf '%s\n' "$candidate"
        exit 0
    fi
done
echo 'No usable perf executable found in the container' >&2
exit 127
"""


class ProfileError(RuntimeError):
    pass


CPU_BACKENDS = ("serial", "pthreads", "openmp")


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=CPU_BACKENDS, default="serial")
    parser.add_argument("--threads", type=int,
                        help="Worker threads; defaults to allocated CPUs for threaded backends")
    parser.add_argument("--image", type=Path, default=Path(DEFAULT_IMAGE))
    parser.add_argument("--apptainer", default="apptainer")
    parser.add_argument("--bazel", default="bazel",
                        help="Bazel/Bazelisk executable inside the container")
    parser.add_argument("--binary", type=Path,
                        help="Use an existing container-compatible profiling binary")
    parser.add_argument("--gprof-binary", type=Path,
                        help="Use an existing binary compiled and linked with -pg")
    parser.add_argument("--args", default=None,
                        help="Quoted program arguments; alternatively put them after --")
    parser.add_argument("--callgrind-args", default=None,
                        help="Override the smaller workload (default: same model, 2000 paths)")
    parser.add_argument("--profilers", nargs="+", choices=("perf", "gprof", "callgrind"),
                        default=None)
    parser.add_argument("--perf-event", default="cpu-clock:u")
    parser.add_argument("--frequency", type=int, default=999)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan without creating files or running tools")
    parser.add_argument("--require-slurm", action="store_true",
                        help="Refuse execution outside a Slurm allocation")
    parser.add_argument("program", nargs=argparse.REMAINDER,
                        help="Program arguments after -- (overrides the default workload)")
    return parser


def normalize_arguments(parser, args):
    if args.frequency <= 0:
        parser.error("--frequency must be positive")
    if args.threads is not None and args.threads <= 0:
        parser.error("--threads must be positive")

    try:
        program = args.program[1:] if args.program[:1] == ["--"] else args.program
        if program and args.args is not None:
            parser.error("use either --args or program arguments after --")
        args.program_args = program or shlex.split(args.args if args.args is not None else DEFAULT_ARGS)
        if args.callgrind_args is not None:
            args.small_args = shlex.split(args.callgrind_args)
        else:
            # Keep the option, model, date grid, seed, and thread settings. Only
            # reduce the path budget and repetitions for instrumentation.
            args.small_args = []
            index = 0
            budget_flags = {"--training-paths", "--pricing-paths", "--iterations", "--warmup"}
            while index < len(args.program_args):
                if args.program_args[index] in budget_flags:
                    if index + 1 == len(args.program_args):
                        parser.error(f"missing value for {args.program_args[index]}")
                    index += 2
                else:
                    args.small_args.append(args.program_args[index])
                    index += 1
            args.small_args += ["--training-paths", "2000", "--pricing-paths", "2000",
                                "--iterations", "1", "--warmup", "0"]
    except ValueError as error:
        parser.error(str(error))

    args.profilers = args.profilers or (
        ["perf", "gprof", "callgrind"] if args.backend == "serial" else ["perf", "callgrind"])
    if args.backend != "serial" and "gprof" in args.profilers:
        parser.error("gprof is restricted to serial: GNU -pg call counts are unreliable "
                     "for multithreaded programs; use perf or callgrind")

    def explicit_threads(arguments):
        values = []
        for index, value in enumerate(arguments):
            if value == "--threads":
                try:
                    count = int(arguments[index + 1])
                except (IndexError, ValueError):
                    parser.error("program --threads requires a positive integer")
                if count <= 0:
                    parser.error("program --threads requires a positive integer")
                values.append(count)
        return values[-1] if values else None

    normal_threads = explicit_threads(args.program_args)
    small_threads = explicit_threads(args.small_args)
    if args.backend == "serial":
        if args.threads is not None or normal_threads or small_threads:
            parser.error("the serial backend does not accept --threads")
    else:
        allocation = (args.cpus_per_task if hasattr(args, "cpus_per_task")
                      else os.environ.get("SLURM_CPUS_PER_TASK"))
        allocated_cpus = int(allocation) if allocation else None
        workers = args.threads or normal_threads or allocated_cpus or 4
        if args.threads is not None and normal_threads not in (None, args.threads):
            parser.error("--threads conflicts with the program workload's --threads")
        if small_threads not in (None, workers):
            parser.error("Callgrind and normal workloads must use the same thread count")
        if allocated_cpus is not None and workers > allocated_cpus:
            parser.error("worker threads exceed the requested/allocated CPUs; request more CPUs")
        args.threads = workers
        if normal_threads is None:
            args.program_args += ["--threads", str(workers)]
        if small_threads is None:
            args.small_args += ["--threads", str(workers)]

    args.image = args.image.expanduser().resolve()
    job = os.environ.get("SLURM_JOB_ID", "local")
    stamp = datetime.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    args.output_dir = (args.output_dir or ROOT / "profiles" / f"{args.backend}_{job}_{stamp}")
    args.output_dir = args.output_dir.expanduser().resolve()

    for path in (ROOT, args.output_dir):
        if any(character in str(path) for character in (",", ":", "\n")):
            parser.error("Apptainer bind paths cannot contain commas, colons, or newlines")

    for field in ("binary", "gprof_binary"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.expanduser().resolve())

    return args


def parse_arguments(argv=None):
    parser = argument_parser()
    return normalize_arguments(parser, parser.parse_args(argv))


class ProfilingRun:
    def __init__(self, args):
        self.args = args
        self.output = args.output_dir
        self.binary = f"/results/bin/{args.backend}"
        self.summary = {
            "started_at": datetime.datetime.now().astimezone().isoformat(),
            "image": str(args.image),
            "backend": args.backend,
            "threads": args.threads,
            "host": platform.node(),
            "platform": platform.platform(),
            "program_args": args.program_args,
            "callgrind_args": args.small_args,
            "perf_event": args.perf_event,
            "frequency": args.frequency,
            "slurm": {key: os.environ[key] for key in
                      ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
                       "SLURM_NTASKS", "SLURM_JOB_NODELIST") if key in os.environ},
            "stages": {},
            "commands": [],
            "binaries": {},
            "status": "running",
        }

    def write_summary(self):
        temporary = self.output / "summary.json.tmp"
        temporary.write_text(json.dumps(self.summary, indent=2) + "\n")
        temporary.replace(self.output / "summary.json")

    def container_command(self, command, cwd="/workspace", environment=None):
        environment = {"OMP_NUM_THREADS": str(self.args.threads or 1),
                       "OMP_DYNAMIC": "FALSE", **(environment or {})}
        return [
            self.args.apptainer, "exec", "--cleanenv",
            "--bind", f"{ROOT}:/workspace",
            "--bind", f"{self.output}:/results",
            "--pwd", cwd, str(self.args.image), "env", "LC_ALL=C",
            *[f"{key}={value}" for key, value in environment.items()], *command,
        ]

    def run(self, label, command, stdout=None, stderr=None,
            cwd="/workspace", environment=None):
        stdout = stdout or f"logs/{label}.stdout"
        stderr = stderr or f"logs/{label}.stderr"
        stdout_path = self.output / stdout
        stderr_path = self.output / stderr
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        full_command = self.container_command(command, cwd, environment)
        print(f"[{label}] {shlex.join(command)}", flush=True)

        start = time.perf_counter()
        with stdout_path.open("w") as out, stderr_path.open("w") as err:
            result = subprocess.run(full_command, stdout=out, stderr=err, cwd=ROOT)

        elapsed = time.perf_counter() - start
        self.summary["commands"].append({
            "label": label, "argv": full_command, "returncode": result.returncode,
            "host_wall_seconds": elapsed, "stdout": stdout, "stderr": stderr,
        })
        self.write_summary()

        if result.returncode:
            tail = "\n".join(stderr_path.read_text(errors="replace").splitlines()[-12:])
            raise ProfileError(f"{label} exited {result.returncode}; see {stderr_path}\n{tail}")

        return stdout_path.read_text(errors="replace").strip()

    def find_tool(self, tool):
        return self.run(f"find-{tool}", ["/bin/sh", "-c", 'command -v "$1"', "sh", tool])

    def snapshot(self, source, name):
        destination = self.output / "bin" / name
        destination.parent.mkdir(exist_ok=True)

        if source is not None:
            if not source.is_file():
                raise ProfileError(f"Binary does not exist: {source}")
            shutil.copy2(source, destination)
        else:
            config = "gprof" if name.endswith("_pg") else "profile"
            expected = (ROOT / ".bazelversion").read_text().strip()
            version = self.run(f"{config}-bazel-version", [self.args.bazel, "--version"])
            if version != f"bazel {expected}":
                raise ProfileError(f"The image needs Bazel {expected}; got {version!r}. "
                                   "Pass --bazel with a visible Bazelisk/binary path, "
                                   "or supply --binary/--gprof-binary.")

            base = [self.args.bazel, "--batch", "--host_jvm_args=-Xmx1024m"]
            execution_root = self.run(f"{config}-execution-root",
                                      base + ["info", f"--config={config}", "execution_root"])
            # Debug paths resolve against the explicitly mounted repository,
            # even after a different configuration replaces Bazel's symlinks.
            mapping = f"--copt=-fdebug-prefix-map={execution_root}=/workspace"
            flags = [f"--config={config}", mapping]
            try:
                jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
                self.run(f"{config}-build",
                         base + ["build", *flags, f"--jobs={jobs}",
                                 f"//implementations/{self.args.backend}:{self.args.backend}"])
            except ProfileError as error:
                raise ProfileError(f"Bazel build failed for {self.args.backend}. Verify the "
                                   "backend is implemented and the image supports C++23 "
                                   f"and std::expected (GCC 13+).\n{error}")

            binary_dir = self.run(f"{config}-binary-dir", base + ["info", *flags, "bazel-bin"])
            self.run(f"{config}-snapshot", ["cp", "--",
                     f"{binary_dir}/implementations/{self.args.backend}/{self.args.backend}",
                     f"/results/bin/{name}"])

        if not destination.is_file():
            raise ProfileError(f"Build did not produce {destination}")

        self.summary["binaries"][name] = {
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "source": str(source) if source else "Bazel build inside container",
            "config": "gprof" if name.endswith("_pg") else "profile",
        }
        return f"/results/bin/{name}"

    def plain(self):
        binary = self.snapshot(self.args.binary, self.args.backend)
        # Also catches incompatible GLIBC/GLIBCXX in supplied host binaries.
        self.run("binary-check", [binary, "--help"])
        output = self.run("plain", [binary, *self.args.program_args],
                          "plain/result.json", "plain/stderr.log")
        result = json.loads(output)
        if (not isinstance(result, dict) or result.get("backend") != self.args.backend or
                not {"price", "mean_ms"}.issubset(result)):
            raise ProfileError(f"Plain run did not return a {self.args.backend} pricing result")

        self.summary["stages"]["plain"] = {"status": "ok", "result": result}
        print(f"Plain run: price={result['price']:.8f}, mean_ms={result['mean_ms']:.3f}",
              flush=True)

    def perf(self):
        perf = self.run("find-perf", ["/bin/sh", "-c", FIND_PERF])
        self.run("perf-version", [perf, "--version"])
        self.run("perf-record", [
            perf, "record", "-m", "16", "-F", str(self.args.frequency),
            "--call-graph", "fp", "-e", self.args.perf_event,
            "-o", "/results/perf/perf.data", "--", self.binary,
            *self.args.program_args,
        ], "perf/result.json", "perf/record.log")

        if not (self.output / "perf/perf.data").is_file():
            raise ProfileError("perf returned success without producing perf.data")

        report = [perf, "report", "-f", "-i", "/results/perf/perf.data", "--stdio"]
        self.run("perf-report", report + ["--no-children", "--sort", "symbol"],
                 "perf/report.txt", "perf/report.log")
        self.run("perf-callgraph", report + ["--children"],
                 "perf/callgraph.txt", "perf/callgraph.log")

    def gprof(self):
        gprof = self.find_tool("gprof")
        self.run("gprof-version", [gprof, "--version"])
        binary = self.snapshot(self.args.gprof_binary, f"{self.args.backend}_pg")
        self.run("gprof-run", [binary, *self.args.program_args],
                 "gprof/result.json", "gprof/run.log", cwd="/results/gprof",
                 environment={"GMON_OUT_PREFIX": "/results/gprof/gmon"})
        profiles = sorted(path for path in (self.output / "gprof").glob("gmon.*")
                          if path.suffix[1:].isdigit())
        if not profiles:
            raise ProfileError("No gmon profile produced; the binary must be compiled "
                               "and linked with -pg and exit normally")

        self.run("gprof-report", [gprof, "-b", binary,
                 *[f"/results/gprof/{path.name}" for path in profiles]],
                 "gprof/report.txt", "gprof/report.log")

    def callgrind(self):
        valgrind = self.find_tool("valgrind")
        annotate = self.find_tool("callgrind_annotate")
        self.run("valgrind-version", [valgrind, "--version"])
        self.run("callgrind-run", [
            valgrind, "--tool=callgrind",
            "--callgrind-out-file=/results/callgrind/callgrind.out",
            self.binary, *self.args.small_args,
        ], "callgrind/result.json", "callgrind/run.log")
        if not (self.output / "callgrind/callgrind.out").is_file():
            raise ProfileError("Callgrind returned success without producing a profile")

        self.run("callgrind-report", [annotate, "/results/callgrind/callgrind.out"],
                 "callgrind/report.txt", "callgrind/report.log")

    def execute(self):
        failures = False
        interrupted = False
        try:
            image = self.args.image.stat()
            self.summary["image_stat"] = {"size": image.st_size, "mtime": image.st_mtime}
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      text=True, capture_output=True)
            self.summary["git_revision"] = revision.stdout.strip() or "uncommitted"
            status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    text=True, capture_output=True)
            self.summary["git_dirty"] = bool(status.stdout.strip())
            self.plain()

            for stage in dict.fromkeys(self.args.profilers):
                try:
                    getattr(self, stage)()
                    self.summary["stages"][stage] = {"status": "ok"}
                except (OSError, ValueError, ProfileError) as error:
                    failures = True
                    self.summary["stages"][stage] = {"status": "failed", "error": str(error)}
                    print(f"{stage}: FAILED (continuing)\n{error}", file=sys.stderr, flush=True)

                self.write_summary()

                report = self.output / stage / "report.txt"
                if report.is_file():
                    print(f"\n== {stage}: first 40 report lines ==", flush=True)
                    print("\n".join(report.read_text(errors="replace").splitlines()[:40]),
                          flush=True)

        except (OSError, ValueError, ProfileError) as error:
            failures = True
            self.summary["fatal_error"] = str(error)
            print(f"Profiling stopped: {error}", file=sys.stderr)
        except KeyboardInterrupt:
            failures = True
            interrupted = True
            self.summary["fatal_error"] = "Interrupted"
        finally:
            self.summary["finished_at"] = datetime.datetime.now().astimezone().isoformat()
            self.summary["status"] = "failed" if failures else "ok"
            self.write_summary()
            print(f"\nResults: {self.output}", flush=True)

        return 130 if interrupted else (1 if failures else 0)


def main(argv=None):
    args = parse_arguments(argv)
    runner = ProfilingRun(args)

    if args.dry_run:
        print("DRY RUN: no tools executed and no files created")
        print(f"Image: {args.image}\nResults: {args.output_dir}")
        if args.binary is None:
            jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
            print(shlex.join(runner.container_command(
                [args.bazel, "--batch", "--host_jvm_args=-Xmx1024m", "build",
                 "--config=profile", f"--jobs={jobs}",
                 f"//implementations/{args.backend}:{args.backend}"])))
        print(shlex.join(runner.container_command([runner.binary, *args.program_args])))
        print(f"Profilers: {', '.join(args.profilers)}")
        print(f"perf: {args.perf_event}, {args.frequency} Hz; host permissions still apply")
        print(f"Callgrind workload: {shlex.join(args.small_args)}")
        return 0

    if args.require_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise ProfileError("This profiling run requires a Slurm allocation; submit it with "
                           "scripts/profile_cluster.py from FEP")

    if not args.image.is_file():
        raise ProfileError(f"Apptainer image not found: {args.image}. "
                           "Use --image with the path on your cluster.")
    if shutil.which(args.apptainer) is None:
        raise ProfileError(f"{args.apptainer!r} is not available; load the cluster's Apptainer module")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    return runner.execute()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ProfileError) as error:
        print(f"profile_apptainer: {error}", file=sys.stderr)
        sys.exit(1)
