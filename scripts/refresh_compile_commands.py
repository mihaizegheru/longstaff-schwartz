#!/usr/bin/env python3
"""Build the project and export Bazel's C++ commands for clangd."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bazel", default=os.environ.get("BAZEL", "bazel"),
                        help="Bazel/Bazelisk executable (default: bazel)")
    parser.add_argument("--output-user-root", type=Path,
                        help="Optional Bazel cache location")
    parser.add_argument("--config", default="debug",
                        help="Bazel configuration (default: debug)")
    args = parser.parse_args()

    bazel = [args.bazel]
    if args.output_user_root is not None:
        bazel.append(f"--output_user_root={args.output_user_root.resolve()}")

    def capture(*arguments):
        return subprocess.check_output(bazel + list(arguments), cwd=ROOT,
                                       text=True).strip()

    # --version is a launcher shortcut and must not follow startup options.
    version = subprocess.check_output([args.bazel, "--version"], cwd=ROOT,
                                      text=True).strip()
    expected_version = (ROOT / ".bazelversion").read_text().strip()
    if version != f"bazel {expected_version}":
        raise RuntimeError(
            f"Expected Bazel {expected_version}, got {version!r}. "
            "Use Bazelisk, or pass --bazel /path/to/the/pinned/bazel.")

    # Materialize dependency headers and Bazel's execution-root symlinks too.
    subprocess.run(bazel + ["build", f"--config={args.config}", "//..."],
                   cwd=ROOT, check=True)
    execution_root = Path(capture("info", f"--config={args.config}",
                                  "execution_root"))
    query = json.loads(capture("aquery", f"--config={args.config}",
                               "--output=jsonproto", "--include_commandline",
                               'mnemonic("CppCompile", //...)'))

    entries = {}
    for action in query.get("actions", []):
        arguments = action.get("arguments", [])
        if "-c" not in arguments:
            raise RuntimeError("A C++ compile action has no source argument")

        source = (execution_root / arguments[arguments.index("-c") + 1]).resolve()
        if not source.is_relative_to(ROOT):
            continue

        entries[str(source)] = {
            "directory": str(execution_root),
            "file": str(source),
            "arguments": arguments,
        }

    if not entries:
        raise RuntimeError("Bazel returned no project C++ compile commands")

    # Atomic replacement keeps editors from reading a partially written file.
    destination = ROOT / "compile_commands.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps([entries[key] for key in sorted(entries)],
                                     indent=2) + "\n")
    temporary.replace(destination)
    print(f"Wrote {len(entries)} compile commands to {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"refresh_compile_commands: {error}", file=sys.stderr)
        sys.exit(1)
