# COMPAT.md — Engine Copy Synchronization Discipline (English mirror)

Chinese canonical: `COMPAT.md`.

## Provenance

`engine/ruleintel/` copied from `E:\dsl_llm_devin_swe2.1_high_r7\src\ruleintel`
(devin_r7 frozen construction edition).

- Copy date: 2026-12-18
- Source directory has no git history (workspace copy); anchored by content manifest hash:
  - engine manifest sha256 (hash-of-hashes over 44 .py files, sorted):
    `d94cbf5442455acf262870296be81c9e6c16fd9b6be950f14871535de2d1b900`
- Verification: under `engine/ruleintel` run
  `find . -type f -name "*.py" | sort | xargs sha256sum | sha256sum` (Linux/Git Bash);
  first column of output should equal the hash above.

## Two-way flow rules

1. Engine-generic fixes/upgrades → developed only in the main repository
   (rule-intelligence upstream), **one-way flow** into this repository.
2. This repository's own code (perception/normalize/transport/demo) → no backflow.
3. Local engine patches: **forbidden in principle**. If truly necessary, register
   below; every patch must state its reason and upstreaming plan.

## Synchronization policy (user-established discipline)

Downstream projects pin the major version: the r7 frozen edition is used until
upstream releases the next major version (r8+) AND a deliberate decision is made
to sync. No minor-version drift chasing. After each sync, recompute the manifest
hash above and update this file.

## Local patch registry

### PATCH-001: count-memory "revisit of expired value" fix (2026-12-20)

- **File**: `engine/ruleintel/conversation_memory.py` — `observe()`'s
  exact-restatement dedupe check gains an `fact.active` filter (one line)
- **Defect**: when a count returns to a historical expired value, restatement
  dedupe matches the superseded old fact and skips new fact creation; the active
  fact stays at the intermediate value and recall answers lag one step behind.
  Found in video-stream field testing (zebra-crossing headcount 14→13→**14**
  revisit scenario), minimal reproduction confirmed
- **Upstreaming**: the same fix committed upstream `highhandli/rule-intelligence`
  (devin_r7, commit `56ff8bd`, with three regression tests, full 327/327 green);
  after upstream release sync this patch registry entry can retire, restoring
  zero-patch status
- **Downstream regression probe**: `demo/_count_revisit_probe.py` (five assertions)

## Upstream correspondence verification (2026-12-19)

Compared against upstream repository `highhandli/rule-intelligence` baseline
commit `debd07616ce20d37629a96641b388b72a235b4a1` (2026-12-18)
`implementations/devin_r7/src/ruleintel`:

- 44 .py files, file set identical
- 41 files byte-identical; 3 files (`hypothesis_induction.py` /
  `premise_gate.py` / `premise_truth.py`) differ only in line endings — upstream
  CRLF, this repository normalized to LF (enforced by `.gitattributes`);
  byte-identical after stripping `\r`
- Conclusion: **engine content equivalent to upstream debd076, zero local patches**.
  All manifest hash differences are caused by line-ending normalization; audit
  against `\r`-stripped content
