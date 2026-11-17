# Clangd with Bazel and C++23

The language server needs both a suitable Clang parser and the project's actual
compiler commands. A successful Bazel build does not automatically export those
commands for the editor.

## Generate the compilation database

Install the pinned Bazel version using Bazelisk, then run from the repository:

```sh
python3 scripts/refresh_compile_commands.py
```

This builds the project and writes `compile_commands.json` at the repository
root using Bazel's C++ compile actions. The commands include C++23, project
headers, GoogleTest headers, and the real working directory. Python 3.9+ is
required. The generated database contains local paths and is ignored by Git.
Regenerate it after changing dependencies, BUILD files, compiler flags, or Bazel
cache locations, and after `bazel clean`.

If Bazel is not on PATH, pass its executable explicitly:

```sh
python3 scripts/refresh_compile_commands.py --bazel "$HOME/.local/bin/bazel"
```

The `.clangd` file points clangd at this database and removes a GCC-only flag
that its parser does not understand. It does not suppress code diagnostics.

## VS Code

Use clangd 21 with the GCC 13 headers on the current Ubuntu development machine.
Clangd 18 advertises an older concepts feature level, which causes GCC 13's
`<expected>` header to hide `std::expected` even with C++23 enabled. Changing the
build compiler or defining standard-library feature macros is unnecessary.

Add these workspace settings in `.vscode/settings.json`, adjusting the binary
path for your machine:

```json
{
    "clangd.path": "/usr/bin/clangd-21",
    "clangd.arguments": [
        "--background-index",
        "--query-driver=/usr/bin/gcc,/usr/bin/g++,/bin/gcc,/bin/g++"
    ]
}
```

Workspace editor settings are ignored by Git so each contributor can select
their own installed tools. If Microsoft's C/C++ extension is also installed,
disable its IntelliSense engine to avoid duplicate diagnostics.

Open this repository folder, then use **clangd: Restart language server** from
the command palette. The Output panel should show clangd 21 and a command loaded
from `compile_commands.json`, rather than a generic fallback command.

To verify without the editor:

```sh
clangd-21 --check=implementations/serial/longstaff_schwartz.cc --tweaks=
```

The empty `--tweaks=` skips refactoring self-tests in check mode; compiler
diagnostics remain enabled. The final log line should report zero errors.
The flags in `clangd.arguments`
configure the server; C++23 and header paths come from the compilation database.

See the [official compile-command guide](https://clangd.llvm.org/design/compile-commands)
and [configuration reference](https://clangd.llvm.org/config).
