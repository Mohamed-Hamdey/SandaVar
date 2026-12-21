# ADR-001: Migration, Naming, and Core Contracts

## Context
The legacy codebase (`sandavar/`) needed to be migrated to the Plan B architecture (`src/kfe/`) while preserving all logic, track arrays, and candidate outputs. We also needed to establish the core data contracts and layer boundaries.

## Decisions
- **D1 (Migration):** Migrated `sandavar/` to `src/kfe/` in a single mechanical commit. Used `legacy-sandavar-final` tag as a rollback point. Proved byte-identical track/candidate hashes via `tools/dev/characterize_golden.py`.
- **D2 (Naming):** Python package is `kfe`. On-disk folder remains `SandaVar`. Product name is KungfuEyes/SandaVar.
- **D3 (Legacy Labels):** 175 candidate labels kept as `legacy_seed` (never negatives, excluded from train/test).
- **D6 (Ontology):** Added `round_active` segment event. `t` (seconds) is the source of truth for time; `frame` is source-video FPS.
- **Layering:** Enforced via `import-linter`. One explicit allowlist for `kfe.io.clip_render -> kfe.pose.coco` (to be removed in S1 when `coco` moves to `core`).

## Consequences
- `pip install -e .` is required for the `src/` layout.
- Core is pure; Perception, Features, Data, and Judge layers depend on it, never the reverse.
- Ontology hash (`6d1943acbda6`) is embedded in every label and model file to prevent silent mismatches.