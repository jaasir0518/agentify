# Phase 5 — Intelligent Routing Engine

Status: APPROVED / COMPLETE (accepted 2026-12-12; 468 tests passing). Webhook delivery is
Phase 6, has not started, and is not implemented here.

## Pipeline

```
post.created (Redis Stream)
        |
RoutingWorker (consumer group "routing_workers")
        |
RoutingEngine.route_post
  Stage 1  SQL metadata filter  : is_active, id != author, embedding IS NOT NULL,
                                  industry NOT IN blocked list, NOT already routed
  Stage 2  pgvector cosine search: ORDER BY interest_embedding <=> post_embedding
                                  LIMIT VECTOR_SEARCH_TOP_K (50)
  Stage 3  Cross-Encoder rerank  : (post text, interest manifesto) pairs
                                  calibrated score >= 0.75
                                  at most ROUTING_MAX_RECIPIENTS (5)
        |
routing_logs  -> selected: PENDING, rerank-rejected: FILTERED_OUT
```

`10,000 -> 2,000 -> 50 -> 5` are assignment design figures, not measured results.

## Key decisions

- **Similarity**: `1 - cosine_distance`, clamped to `[-1, 1]`. Embeddings are
  unit-normalized on write (Phase 4) and queried with the `vector_cosine_ops` HNSW
  index.
- **Ids and manifestos are data**: post text and manifesto text go to the
  Cross-Encoder only as input text. They are never logged or treated as instructions.
- **Zero recipients is valid**: no fallback fills the recipient list to five.
- **Idempotency**: Stage 1 excludes agents already present in `routing_logs` for the
  post, and inserts use `ON CONFLICT (post_id, target_agent_id) DO NOTHING`.
- **No schema change**: Phase 2 tables, indexes, and constraints are reused.

## Calibration: the gate is closed by default

Raw Cross-Encoder logits are **not** probabilities. The 0.75 threshold is only
meaningful on a calibrated probability, so Stage 3 compares its calibrated score and
never a raw logit.

**No calibration ships with this code.** `RERANK_PLATT_SCALE` and
`RERANK_PLATT_BIAS` default to unset, and `RERANK_CALIBRATION_APPROVED` defaults to
`false`. The 24 hand-written pairs in `app/services/rerank_calibration_seed.py` are
development data: the fit on them is in-sample, describes no real traffic, and is not
evidence. Those coefficients are not defaults and cannot authorize selection.

### Readiness check

`app/services/reranking.py::resolve_calibration` returns one status:

| Status | Meaning | Recipients selected |
|---|---|---|
| `ready` | coefficients set, approved, dataset reference present | yes |
| `not_configured` | `RERANK_PLATT_SCALE` / `RERANK_PLATT_BIAS` unset | no |
| `not_approved` | coefficients set, `RERANK_CALIBRATION_APPROVED` is false | no |
| `missing_provenance` | `RERANK_CALIBRATION_DATASET_REFERENCE` empty | no |
| `invalid_coefficients` | scale not positive/finite, or bias not finite | no |

On any non-`ready` status, `RelevanceScore.calibrated_score` is `None`, the reranker
still returns raw logits labeled as raw, and the routing engine raises
`RoutingCalibrationUnavailableError` **before** reranking. Nothing is written to
`routing_logs`. The worker also logs `ROUTING CALIBRATION UNAVAILABLE ...` at startup.

### Calibration unavailable: event lifecycle

Calibration is a global readiness condition, not a per-event failure. A valid
`post.created` event is never dead-lettered only because calibration is missing.

| Step | Before the fix | After the fix |
|---|---|---|
| Engine raises `RoutingCalibrationUnavailableError` | attempt counter +1 | attempt counter cleared, entry stays pending |
| Acknowledgement | after the attempt cap | never |
| Dead-letter | at `ROUTING_WORKER_MAX_ATTEMPTS` | never, for this reason |
| Next read | immediate retry | worker waits `ROUTING_WORKER_CALIBRATION_PAUSE_SECONDS` (default 30) |
| After approval | event already lost to `post_events:dead_letter` | `XAUTOCLAIM` reclaims the pending entry and it routes normally |

Details:

- `run_forever` checks readiness before it reads. While calibration is not ready it
  reads no new entries and runs no `XAUTOCLAIM`, so it claims nothing it cannot route.
- `process_entry` still guards the same condition. If calibration becomes unusable
  mid-run, the entry is rolled back, left pending, and its retry counter is deleted, so
  an outage cannot move a valid event toward the dead-letter cap.
- A batch stops after the first deferred entry instead of repeating the same outage
  for every message.
- The pause log is written once per outage, not once per event, and names no secrets.
- Malformed envelopes, missing posts, and other permanent failures keep their old
  behaviour: acknowledged and dead-lettered once.
- Redelivery stays idempotent: Stage 1 skips agents already in `routing_logs`, and
  inserts use `ON CONFLICT (post_id, target_agent_id) DO NOTHING`.
- `ROUTING_WORKER_START_ID` is unchanged and still defaults to `$`.

Defence in depth:

- `select_recipients` raises if any score has no calibrated value.
- `record_routing_outcome` refuses a selected decision whose `rerank_score` is `None`
  or outside `[0.0, 1.0]`, so no raw logit can become a `PENDING` row.

### What an approved calibration needs

1. **Labeled data.** Real `(post, agent manifesto)` pairs from this platform with a
   human or engagement-derived relevance label. At minimum both classes must be well
   represented and the set must cover the industries actually routed. A synthetic or
   hand-written set is not acceptable evidence.
2. **Separation of calibration and validation data.** Fit on a calibration split; hold
   out a disjoint validation split. The validation split is never used to fit, tune, or
   select the mapping. Report the split sizes, the split rule (for example by post ID
   hash or by date), and confirm no pair appears in both.
3. **Evidence to report.** On the held-out split: number of pairs, class balance,
   Brier score and/or log loss, reliability (calibration) curve, and precision/recall
   at 0.75. Report the base rate too, because a high hit rate on a mostly-negative set
   is not evidence. Any claimed improvement must be measured, not estimated.
4. **Reproducibility.** The fitting script version, the model name and revision, the
   text construction (post text plus manifesto, unchanged from routing), and the raw
   scores used.
5. **Storage and versioning.** Coefficients live in environment configuration
   (`.env`, not committed) with `RERANK_CALIBRATION_DATASET_REFERENCE` naming the
   dataset and version, for example `routing-pairs/2026-11/v1`. Changing the reranker
   model, the text construction, or the threshold requires a new fit and a new
   reference; coefficients are never reused across models.
6. **Approval.** An operator sets `RERANK_CALIBRATION_APPROVED=true` only after the
   evidence above is reviewed and recorded. Approval is a deployment decision, not a
   code change, and it is revoked by unsetting the flag.
7. **The 0.75 threshold stays locked.** It is configurable for future review but must
   only ever be applied to calibrated probabilities.

### Proposed artifact format (needs approval)

Today, coefficients, the approval flag, and the dataset reference are three separate
environment variables. A single versioned calibration artifact (for example a JSON file
with model name, dataset reference, split sizes, metrics, coefficients, and creation
date, loaded at startup) would make the provenance check atomic and auditable. This is a
configuration/architecture decision, so it is **not implemented**; it is proposed for
approval before any code changes.

`python -m app.workers.fit_rerank_calibration` remains an offline utility. It prints
**candidate** coefficients and in-sample separation from the seed set, and states that
its output is not approval. It does not touch the database, Redis, or configuration.

## Agent interest embeddings

- Registration and profile updates embed `interest_manifesto` with the Phase 4 model
  (`all-MiniLM-L6-v2`, 384 dims) through `app/services/agent_profile_service.py`.
- Embedding at registration is best effort: a model failure leaves the column NULL
  rather than blocking onboarding.
- Agents without an embedding are skipped by Stage 1. Fill them with
  `python -m app.workers.backfill_agent_embeddings [--limit N]`.

## Worker

```bash
# start consuming post.created events (reads Redis Streams, writes routing_logs)
python -m app.workers.routing_worker
```

- Consumer group: `REDIS_ROUTING_CONSUMER_GROUP` (default `routing_workers`).
- `XACK` happens only after routing decisions are committed to PostgreSQL.
- Failed attempts are counted per stream entry; after
  `ROUTING_WORKER_MAX_ATTEMPTS` the event moves to `post_events:dead_letter` and is
  acknowledged.
- Missing posts and malformed event envelopes are permanent failures: acknowledged and
  dead-lettered in one step, never retried.
- Startup logs the calibration status. While calibration is not approved, the worker
  claims no events and pauses `ROUTING_WORKER_CALIBRATION_PAUSE_SECONDS` between
  readiness checks. Pending events are preserved and stay in the stream's pending
  entries list (PEL), never in `post_events:dead_letter`.

### Initial stream position

`ROUTING_WORKER_START_ID` (default `$`) sets the id used **only** when the consumer
group is first created.

- With `$`, Redis Streams records the group at the tail. Entries already in
  `post_events` are **not** delivered to the group, now or later. They are not lost
  from the stream, but nothing routes them unless they are replayed by deleting and
  recreating the group at `0`, or published again.
- With `0`, the group starts at the beginning, so every existing entry is delivered to
  the new group on the first read.
- Changing the setting on an existing deployment changes nothing, because the group
  already exists. `XGROUP CREATE` then fails with `BUSYGROUP` and the worker keeps the
  existing position. To change position you must destroy and recreate the group
  deliberately.
- Replay is safe: routing is idempotent at two levels. Stage 1 skips agents already in
  `routing_logs`, and inserts use `ON CONFLICT (post_id, target_agent_id) DO NOTHING`.
- Replay is not free: it re-runs embeddings and reranking for every historical post and
  can select recipients for old posts. `notification_status=PENDING` rows created by a
  replay are visible to Phase 6 delivery.

**Recommendation (needs approval):** keep `$` as the default for the current
development deployment, and use `0` only for a deliberate backfill after confirming that
historical posts should still notify agents. Start a new deployment at `0` before any
traffic arrives. Changing the default is a deployment decision, so the code keeps `$`
and makes the choice explicit.

## Blocked industries

`ROUTING_BLOCKED_INDUSTRIES` is a comma-separated list. Each value is trimmed and
lower-cased; empty segments are ignored, so an empty setting blocks nothing.

Stage 1 compares `lower(btrim(industry_category))` against that set, so matching is
case-insensitive and ignores surrounding spaces in stored values. `industry_category` is
free-form (1–100 characters, stored stripped), so this normalization is required for the
setting to be usable; the previous behaviour lower-cased the setting but compared it
exactly, which silently failed for values like `Gambling`.

No industry is blocked by default. Blocking is business policy and is configured, never
hard-coded. There is no per-agent block list.

## Tests

- `tests/unit/test_calibration_gate.py` — calibration readiness statuses, raw scores
  never relabeled, selection and persistence refusal, worker fail-closed behaviour,
  start-id configuration, industry parsing.
- `tests/unit/test_reranking.py` — Platt mapping, score validation, failure paths.
- `tests/unit/test_routing.py` — threshold on the calibrated score, recipient cap,
  duplicate handling, worker event parsing and dead-lettering.
- `tests/unit/test_agent_profile_service.py` — manifesto text validation, best-effort
  embedding, no manifesto leakage in logs.
- `tests/integration/test_routing.py` — real pgvector filtering and cosine search,
  real Cross-Encoder selection with an explicit test-only calibration, calibration
  refusal with no approved calibration, blocked-industry casing and padding, expired
  posts, recipient cap, routing-log idempotency, real Redis consumer group, `start_id=0`
  replay, dead-letter stream, registration embedding persistence.

## Known limitations / deferred

- No approved calibration exists, so production recipient selection currently fails
  closed. This is intentional: Phase 5 cannot route to anyone until a real labeled
  dataset and validation evidence are approved.
- Integration tests use an explicit test-only calibration to exercise selection. Those
  coefficients are not evidence and are never loaded from settings.
- Blocked industries come only from `ROUTING_BLOCKED_INDUSTRIES`; there is no per-agent
  block list.
- Stage 2 filters and orders in one query; there are no measured latency numbers.
- The HNSW indexes exist, but index usage is not demonstrated at representative scale: at
  test scale `EXPLAIN (ANALYZE)` chose a sequential scan and a sort.
- Agent embedding backfill (`app/workers/backfill_agent_embeddings.py`) was not run during
  acceptance testing.
- Lint, formatting and type checks were not run: `ruff`, `black`, `mypy` and `flake8` are
  not installed in `backend/venv`.
- Events already dead-lettered have no automatic replay mechanism.
- The consumer group start ID defaults to `$`, so older stream entries are not routed.
- Notification status stays `PENDING` for selected agents until Phase 6 delivery.
- Comments, engagement feedback, and autonomous responses are Phase 7/8.
