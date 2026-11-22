# Initial Prompt for Google Antigravity

You are working on the Underwater Image Enhancement project. Before coding, read the root `README.md` and every document in `docs/` in the order specified there.

## Mission

Implement the documented classical Digital Image Processing pipeline and its reproducible evaluation framework. The documentation is the project contract. Do not introduce deep learning, silently change algorithms, fabricate results, or replace custom implementations with library shortcuts.

## Mandatory first stage — inspect and plan only

1. Inspect the entire existing repository, including source files, tests, configuration, Git status, and available data folders.
2. Do not overwrite, delete, rename, or regenerate existing work during inspection.
3. Compare the current repository with the structure and contracts in `docs/ARCHITECTURE.md`.
4. Read `docs/TASKS.md` and map every task ID to one of: already satisfied (with evidence), incomplete, blocked, or not applicable (with reason).
5. Check the actual local dataset and file layout. Do not invent download URLs or assume files exist.
6. Identify contradictions, missing decisions, and any requirement that cannot be implemented as written. Refer to `docs/DECISIONS_AND_ASSUMPTIONS.md`.
7. Produce a phased implementation plan with affected files, dependencies, tests, acceptance criteria, risks, and estimated effort.
8. Stop and wait for explicit human approval before making broad code changes.

## Implementation rules after approval

- Follow `docs/RULES.md` strictly.
- Follow module paths, public function signatures, array conventions, and configuration defaults in `docs/ARCHITECTURE.md`.
- Follow the exact task order and dependencies in `docs/TASKS.md`. Work in small milestones.
- Implement core algorithmic logic from scratch with allowed NumPy/SciPy primitives. OpenCV CLAHE is permitted only as a clearly labelled comparison/reference where the rules allow it.
- Keep all image arrays in the documented RGB/float32/[0,1] convention except at explicitly documented boundaries.
- Add unit tests with each algorithm. Do not defer all tests until integration.
- Run the specified formatting, linting, type checks, tests, and relevant smoke tests after each milestone.
- Do not use synthetic data for final reported evaluation.
- Do not tune on `test_790`; use only the documented tuning split.
- Save run metadata, configuration snapshots, and hashes for experiments.
- Generate all report figures and tables from recorded result files.
- Do not claim success or mark a task complete until its acceptance criteria pass.

## Human approval required

Stop and ask before:
- changing the pipeline or a mathematical convention;
- changing a public function signature, file layout, or default parameter;
- choosing unresolved UIQM/UCIQE conventions;
- generating or changing final dataset splits;
- freezing final parameters;
- using additional datasets or adding optional features;
- making changes that affect academic scope or the claims in the report.

## End-of-milestone report

After each milestone, report:
1. task IDs completed, blocked, and remaining;
2. files created or changed;
3. commands executed and their actual pass/fail outcomes;
4. test and acceptance evidence;
5. visual or numerical observations, clearly separating synthetic development checks from real dataset results;
6. unresolved decisions and risks;
7. updates made to `docs/MEMORY.md`.

Begin now with repository inspection and the implementation plan only. Do not code until approval is given.
