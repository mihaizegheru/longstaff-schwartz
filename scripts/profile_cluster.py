#!/usr/bin/env python3
"""Submit a configurable CPU profiling job to UPB's Slurm/Apptainer cluster."""

import datetime
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from profile_apptainer import ROOT, ProfileError, argument_parser, normalize_arguments


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise ValueError("must be positive")
    return number


def parse_arguments(argv=None):
    parser = argument_parser()
    parser.description = __doc__
    parser.set_defaults(profilers=None)
    resources = parser.add_argument_group("Slurm resources (one shared-memory task)")
    resources.add_argument("--partition", default="haswell")
    resources.add_argument("--cpus-per-task", type=positive_integer,
                           help="Defaults to 1 for serial or the requested worker count")
    resources.add_argument("--mem", default="4G", help="Memory per node, e.g. 4G or 8192M")
    resources.add_argument("--time", default="00:10:00", help="Slurm wall-time limit")
    resources.add_argument("--nodelist", help="Optional specific compute node")
    resources.add_argument("--constraint", help="Optional Slurm node feature constraint")
    resources.add_argument("--account", help="Optional Slurm account; use your actual association")
    resources.add_argument("--qos")
    resources.add_argument("--reservation")
    resources.add_argument("--hint", choices=("nomultithread", "multithread"))
    resources.add_argument("--exclusive", action="store_true")
    resources.add_argument("--cpu-bind", choices=("cores", "threads", "none"), default="cores")
    resources.add_argument("--job-name")
    resources.add_argument("--job-dir", type=Path,
                           help="New directory for submission metadata and Slurm logs")
    resources.add_argument("--module", action="append", default=[], dest="modules",
                           help="Optional host environment module; repeat for multiple modules")
    resources.add_argument("--python", default="python3", help="Python executable on compute nodes")
    resources.add_argument("--sbatch", default="sbatch")
    resources.add_argument("--srun", default="srun")
    args = parser.parse_args(argv)

    # Callgrind needs no performance-counter permissions. perf is opt-in here;
    # the cluster's host policy can block it even inside Apptainer.
    if args.profilers is None:
        args.profilers = ["callgrind"]

    stamp = datetime.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    args.job_dir = (args.job_dir or ROOT / "profiles" / f"{args.backend}_{stamp}")
    args.job_dir = args.job_dir.expanduser().resolve()
    args.output_dir = args.output_dir or args.job_dir / "results"
    args = normalize_arguments(parser, args)
    if args.job_dir.is_relative_to(args.output_dir):
        parser.error("--output-dir must not contain the job directory; use a separate results directory")
    args.cpus_per_task = args.cpus_per_task or args.threads or 1
    args.job_name = args.job_name or f"lsm-{args.backend}"

    if not re.fullmatch(r"[1-9][0-9]*[KMGTkmgt]?", args.mem):
        parser.error("--mem must be a positive Slurm memory size such as 4G or 8192M")

    for field in ("partition", "time", "nodelist", "constraint", "account", "qos",
                  "reservation", "job_name", "python", "sbatch", "srun"):
        value = getattr(args, field)
        if value is not None and (not value or any(char in value for char in "\r\n\0")):
            parser.error(f"invalid value for --{field.replace('_', '-')}")

    return args


def runner_command(args):
    command = [
        args.python, "-u", str(ROOT / "scripts/profile_apptainer.py"),
        "--require-slurm", "--backend", args.backend, "--image", str(args.image),
        "--apptainer", args.apptainer, "--bazel", args.bazel,
        "--output-dir", str(args.output_dir),
        "--frequency", str(args.frequency), "--perf-event", args.perf_event,
        "--callgrind-args=" + shlex.join(args.small_args),
        "--profilers", *args.profilers,
    ]
    if args.threads is not None:
        command += ["--threads", str(args.threads)]
    if args.binary is not None:
        command += ["--binary", str(args.binary)]
    if args.gprof_binary is not None:
        command += ["--gprof-binary", str(args.gprof_binary)]
    return command + ["--", *args.program_args]


def batch_script(args):
    step = [args.srun, "--nodes=1", "--ntasks=1",
            f"--cpus-per-task={args.cpus_per_task}", f"--cpu-bind={args.cpu_bind}",
            "--export=ALL", *runner_command(args)]
    lines = ["#!/bin/bash -l", "set -euo pipefail", "export LC_ALL=C",
             f"cd -- {shlex.quote(str(ROOT))}"]
    lines += [f"module load {shlex.quote(module)}" for module in args.modules]
    lines += ["", "# All builds and profiling execute inside this allocated job step.",
              "exec " + shlex.join(step), ""]
    return "\n".join(lines)


def sbatch_command(args):
    command = [args.sbatch, "--parsable", "--nodes=1", "--ntasks=1",
               f"--partition={args.partition}", f"--cpus-per-task={args.cpus_per_task}",
               f"--mem={args.mem}", f"--time={args.time}", f"--job-name={args.job_name}",
               f"--chdir={ROOT}", f"--output={args.job_dir / 'slurm-%j.out'}",
               "--export=ALL"]
    for field in ("nodelist", "constraint", "account", "qos", "reservation", "hint"):
        value = getattr(args, field)
        if value is not None:
            command.append(f"--{field}={value}")
    if args.exclusive:
        command.append("--exclusive")
    return command + [str(args.job_dir / "job.sbatch")]


def main(argv=None):
    args = parse_arguments(argv)
    script = batch_script(args)
    command = sbatch_command(args)

    if args.dry_run:
        print("DRY RUN: no files created, no job submitted, no container started")
        print(shlex.join(command))
        print("\n" + script)
        print(f"\nResults: {args.output_dir}")
        return 0

    if shutil.which(args.sbatch) is None:
        raise ProfileError("sbatch is unavailable; run this command on FEP after copying "
                           "or cloning the project there (use --dry-run locally)")
    if not args.image.is_file():
        raise ProfileError(f"Image not found on this machine: {args.image}; use --image")
    if args.output_dir.exists():
        raise ProfileError(f"Results directory already exists: {args.output_dir}")

    args.job_dir.mkdir(parents=True, exist_ok=False)
    (args.job_dir / "job.sbatch").write_text(script)
    metadata = {
        "status": "submitting", "backend": args.backend,
        "submitted_at": datetime.datetime.now().astimezone().isoformat(),
        "resources": {field: getattr(args, field) for field in
                      ("partition", "cpus_per_task", "mem", "time", "nodelist", "constraint",
                       "account", "qos", "reservation", "hint", "exclusive", "cpu_bind")},
        "program_args": args.program_args, "callgrind_args": args.small_args,
        "output_dir": str(args.output_dir), "sbatch_command": command,
        "runner_command": runner_command(args),
    }
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (args.job_dir / "sbatch.stdout").write_text(result.stdout)
    (args.job_dir / "sbatch.stderr").write_text(result.stderr)
    if result.returncode:
        metadata["status"] = "submission_failed"
        (args.job_dir / "submission.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise ProfileError(f"Slurm rejected the submission: {result.stderr.strip()}\n"
                           f"Details: {args.job_dir}")

    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdigit():
        metadata["status"] = "submission_response_unknown"
        (args.job_dir / "submission.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise ProfileError(f"Unexpected sbatch response {result.stdout!r}; inspect squeue "
                           "before resubmitting to avoid duplicate jobs")

    metadata.update(status="submitted", job_id=job)
    (args.job_dir / "submission.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Submitted job {job}: {args.backend}, {args.cpus_per_task} CPU(s), "
          f"{args.mem}, {args.time}, partition={args.partition}")
    print(f"Log: {args.job_dir / ('slurm-' + job + '.out')}")
    print(f"Results: {args.output_dir}")
    print(f"Monitor: squeue -j {job}")
    print(f"Accounting: sacct -j {job} --format=JobID,State,Elapsed,AllocCPUS,MaxRSS,ExitCode")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ProfileError) as error:
        print(f"profile_cluster: {error}", file=sys.stderr)
        sys.exit(1)
