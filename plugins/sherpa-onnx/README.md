# sherpa-onnx agent plugin

Shared skills for coding agents working in this repository: how to configure
and build with CMake, run GoogleTest/pytest and cpplint, follow the
model-dispatch architecture when adding models, and mirror config/API changes
across language bindings.

The agent-agnostic marketplace entry is `.agents/plugins/marketplace.json`.
Claude Code and Codex consume the same plugin folder via their overlays.

## Install from the marketplace

### Claude Code

```sh
claude plugin marketplace add k2-fsa/sherpa-onnx
claude plugin install sherpa-onnx@sherpa-onnx
```

### Codex

```sh
codex plugin marketplace add k2-fsa/sherpa-onnx
codex plugin add sherpa-onnx@sherpa-onnx
```

### Test a branch from a local checkout

Check out the branch, then run the same commands from the parent directory
with `./sherpa-onnx` in place of `k2-fsa/sherpa-onnx`.

In Claude Code, the local and published marketplaces share a name. Use a
separate [Claude Code configuration directory](https://code.claude.com/docs/en/env-vars)
for the test so adding the branch does not replace your usual registration.
For example, from the parent directory on macOS or Linux:

```sh
test_config="$(mktemp -d)"
CLAUDE_CONFIG_DIR="$test_config" claude plugin marketplace add ./sherpa-onnx
CLAUDE_CONFIG_DIR="$test_config" claude plugin install sherpa-onnx@sherpa-onnx
CLAUDE_CONFIG_DIR="$test_config" claude plugin list
```

If you are intentionally switching sources in your regular profile, add the
local source, then restore it with `claude plugin marketplace add
k2-fsa/sherpa-onnx` after testing. If your Claude Code version refuses to
replace the existing registration, use the separate configuration directory
above rather than removing your regular marketplace.

The plugin includes three skills: `sherpa-onnx-build`,
`sherpa-onnx-architecture`, and `sherpa-onnx-bindings`.
Clean installs from a local checkout were verified on Windows with
Claude Code 2.1.336 and Codex CLI 0.173.0-alpha.4.1.
