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

In Claude Code, the local and published marketplaces have the same name.
Use a separate Claude Code profile if you want to leave your usual install
untouched. Otherwise, if `claude plugin marketplace list` shows the published
`sherpa-onnx` marketplace, note the scope of any installed plugin and run
`claude plugin marketplace remove sherpa-onnx` before adding the local copy.
Removing the marketplace also uninstalls its plugins.

After testing, remove the local registration with the same `remove` command
and restore the published one with
`claude plugin marketplace add k2-fsa/sherpa-onnx`. Reinstall the plugin at
its previous scope if you had it installed.

The plugin includes three skills: `sherpa-onnx-build`,
`sherpa-onnx-architecture`, and `sherpa-onnx-bindings`.
Clean installs from a local checkout were verified on Windows with
Claude Code 2.1.336 and Codex CLI 0.173.0-alpha.4.1.
