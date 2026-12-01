# neuro_py Agent Guide

Use this file as the Codex entry point for repository-specific instructions.

Primary guidance lives in [.github/copilot-instructions.md](.github/copilot-instructions.md). Those instructions are intentionally written to work for GitHub Copilot, Codex, and similar coding agents.

Additional scoped guidance:

- When editing `neuro_py/io/loading.py`, also follow `.github/instructions/io-loading.instructions.md`.

Working rules for Codex:

- Prefer the smallest targeted change that fixes the root cause.
- Preserve public APIs unless the task explicitly requires a breaking change.
- Add or update a regression test in the matching `tests/` area when behavior changes.
- Use type hints on function signatures and numpydoc docstrings for public functions.
- Keep production code clean under the pinned `ty` checker; follow the detailed type-checking rules in `.github/copilot-instructions.md`.
- Before every push, run the full pinned `ty check` in the project's development environment and require it to pass. Enable the repository's pre-push hook using `git config --local core.hooksPath .githooks`.
- Run the narrowest relevant pytest target you can before finishing, and clearly report if you could not run tests.
- Before merging a pull request, wait for every required GitHub check to complete successfully and verify the final check status immediately before merging. Never merge while checks are pending, skipped, or failing.
- Preserve scientific behavior, units, shapes, and `nelpy` semantics unless the task explicitly requires a change.
- For loader work, follow `.github/instructions/io-loading.instructions.md` and keep missing-data behavior aligned with nearby loaders.
- Prefer vectorized changes and avoid unnecessarily materializing large arrays or lazy loader views.
