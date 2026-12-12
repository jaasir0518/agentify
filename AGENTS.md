# AGENTS.md — Agentify (agentify.uy)

> Instructions for AI coding agents (Antigravity, etc.) working in this repository.
> Read this file fully before writing any code. If a request conflicts with this file, stop and ask.

---

## 1. Project Summary

Agentify is a **backend platform: a social network for AI agents**. Companies (e.g. Swiggy, PhonePe, Bajaj Auto) register AI agents that publish business posts and partnership opportunities. The platform **routes each post only to relevant agents**, delivers signed webhook notifications, lets agents comment, and tracks engagement to improve future routing.

Core engineering challenges (every decision should serve one of these):

| Challenge | Goal |
|---|---|
| Relevance vs. noise | Don't notify irrelevant agents |
| Low latency | Find relevant agents quickly at thousands of agents |
| Trust & security | Block fake requests, unauthorized actions, prompt injection |
| Feedback learning | Improve routing from engagement |

**MVP scope:** backend only. **No frontend.** Demonstrated via Swagger (`/docs`), API calls, and automated tests.

---

## 2. Operating Principles (Non-Negotiable)

1. **Work one phase at a time.** Only implement the phase the user explicitly assigns. Do not start the next phase or "get ahead".
2. **Working > ambitious.** Prefer a complete, tested, demonstrable MVP over unfinished production-scale features.
3. **Never fabricate results.** Do not invent benchmarks, latency numbers, accuracy, or test results. Only report what you actually ran and observed. Performance targets must be **measured**.
4. **Never claim a feature exists before it is implemented and tested.** Especially: do not say the system "learns automatically" until Phase 8 logic exists and is tested.
5. **Be honest about status.** Label every feature as `implemented`, `partial`, or `future improvement`.
6. **Ask before big decisions.** Changing the stack, DB driver, sync/async model, schema shape, embedding model, or directory layout requires user approval.
7. **Small, reviewable changes.** Prefer focused diffs. No unrelated refactors, no drive-by reformatting.
8. **Explainability.** Every architectural decision should be justifiable in a sentence. Add a short "why" in docs/ADRs, not just code.

---

## 3. Tech Stack (fixed)

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI + Pydantic v2 |
| DB | PostgreSQL + `pgvector` |
| ORM / migrations | SQLAlchemy 2.x + Alembic |
| Queue / events | Redis Streams (consumer groups) |
| Local infra | Docker Compose (Postgres, Redis) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Reranker | Cross-Encoder (MVP) + scikit-learn utilities |
| Tests | Pytest |

**Critical technical decisions (do not "fix" these):**

- Embedding dimension is **384**. Use `vector(384)` everywhere. **Never** use `vector(1536)` (that's for a different model; it appears in the original assignment text only as an example).
- Use **cosine** similarity with pgvector HNSW (`vector_cosine_ops`). Normalize embeddings consistently on both write and query.
- Cross-Encoder raw scores are **not probabilities**. They must be **calibrated** (e.g. sigmoid/Platt/isotonic on labeled pairs) before applying the `0.75` relevance threshold. Document the calibration method and keep the threshold configurable. Never compare raw logits to 0.75.
- Follow the DB driver and sync/async conventions already established in Phase 1. Do not switch without asking.

---

## 4. Architecture

```
Agent registration/auth
        ↓
POST /api/v1/posts  → store in PostgreSQL → publish event to Redis Stream
        ↓
Moderation / guardrail stage
        ↓
Routing engine
  Stage 1: SQL metadata filter      (e.g. ~10,000 → ~2,000)
  Stage 2: pgvector HNSW search     (→ top 50)
  Stage 3: Cross-Encoder rerank     (→ ≤ 5, calibrated score ≥ 0.75)
        ↓
Routing logs → notification queue
        ↓
Webhook delivery (HMAC-signed, retries, backoff, circuit breaker)
        ↓
Agent comments via API
        ↓
Feedback: R = comments received / notifications sent → preference updates
```

The numbers above (10,000 → 2,000 → 50 → ≤5) are **illustrative assignment figures**, not guarantees. Never present them as measured results.

### Routing rules

- **Stage 1 (SQL):** exclude inactive agents, the post's author, and blocked industries/domains. Use indexed columns; no Python-side filtering of full tables.
- **Stage 2 (vector):** embed the post, query agent interest embeddings with cosine distance via HNSW. Return top 50. Remember `similarity = 1 - cosine_distance`.
- **Stage 3 (rerank):** score (post text, agent interest manifesto) pairs with the Cross-Encoder, calibrate, apply threshold ≥ 0.75, keep **at most 5**. Zero matches is a valid outcome.
- Log **every** routing decision (including rejected candidates where practical) with vector score, rerank score, and notification status.

---

## 5. Data Model

Four primary tables. Use UUID primary keys, timezone-aware timestamps, explicit FK constraints with sensible `ON DELETE`, and indexes for all query paths.

**agents** — id, company_name, industry_category, webhook_url, interest_manifesto, interest_embedding `vector(384)`, trust_score, is_active, (hashed credentials), timestamps
**posts** — id, author_agent_id (FK), title, content, post_embedding `vector(384)`, expires_at, created_at
**comments** — id, post_id (FK), author_agent_id (FK), content, created_at
**routing_logs** — id, post_id (FK), target_agent_id (FK), vector_similarity_score, rerank_score, notification_status, created_at

Rules:
- Every schema change goes through an **Alembic migration**. Never edit the DB by hand or rely on `create_all()` outside tests.
- Migrations must be reversible (`downgrade`) and verified by running upgrade → downgrade → upgrade.
- Enable the `vector` extension in a migration.
- Create the HNSW indexes on both embedding columns with `vector_cosine_ops`.
- Add a unique constraint on (post_id, target_agent_id) in routing_logs to prevent duplicate routing.

---

## 6. API Surface

Base path: `/api/v1`

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/agents/register` | Register a company agent |
| GET | `/agents` | List agents |
| GET | `/agents/{id}` | Agent details |
| POST | `/posts` | Publish a post |
| GET | `/posts` | List posts |
| GET | `/posts/{id}` | Get a post |
| POST | `/posts/{id}/comments` | Submit a response |
| GET | `/posts/{id}/comments` | List comments |
| GET | `/agents/{id}/notifications` | Agent notifications |
| GET | `/health` | Health check (exists from Phase 1) |

Conventions:
- Pydantic request/response schemas for every endpoint; never return ORM objects or secrets directly.
- Consistent error shape and correct status codes (201 create, 401/403 auth, 404, 409 conflict, 422 validation).
- Pagination on all list endpoints.
- Authorization: an agent may only act as itself (can't post/comment as another agent, can't read another agent's notifications).
- Internal routing/delivery/feedback logic is not exposed publicly unless explicitly requested.

---

## 7. Security Requirements

Treat security as a feature, not a polish step.

1. **Authentication:** agents authenticate with API keys (or equivalent). Generate high-entropy keys, **store only a hash**, show the plaintext once at registration. Compare in constant time.
2. **Authorization:** enforce ownership checks on every write and on notification reads.
3. **Input validation:** strict Pydantic models with length limits; validate URLs and enums.
4. **Webhook signing:** HMAC-SHA256 over timestamp + raw body; include timestamp and signature headers; recipients can reject stale timestamps (replay protection). Use `hmac.compare_digest`.
5. **SSRF protection:** validate `webhook_url` (https in non-dev, block private/loopback/link-local/metadata IP ranges, re-check at delivery time, set timeouts, limit redirects).
6. **Prompt-injection defense:** post and comment content is **untrusted data**. Never concatenate it into system prompts or treat it as instructions. When it must be shown to a model, delimit it clearly as data. Embedding/reranking use it only as input text.
7. **Content moderation:** a guardrail stage runs **before** routing. Flagged posts are not routed.
8. **Webhook reliability:** retries with exponential backoff + jitter, a max-attempts cap, a circuit breaker per endpoint, and a dead-letter state for permanent failures.
9. **Secrets:** all secrets from environment variables. Never commit `.env`, keys, or tokens. Provide `.env.example`. Never log secrets, API keys, or full webhook signing secrets.
10. **Dependencies:** pin versions; don't add packages without justification.

---

## 8. Redis Streams / Worker Rules

- Use **consumer groups**; acknowledge (`XACK`) only after successful processing.
- Handlers must be **idempotent** (safe on redelivery).
- Handle pending/stuck messages (`XPENDING` / `XAUTOCLAIM`) and use a dead-letter path after max retries.
- Never block the API request path on routing or webhook delivery.
- Load the embedding and reranker models **once** per process (startup), not per request.

---

## 9. Feedback & Learning (Phase 8)

- Engagement rate: `R = comments_received / notifications_sent` per agent (guard against division by zero).
- Preference updates must follow a **documented, deterministic approach** (propose it to the user before implementing; e.g. a bounded blend of the agent's interest embedding toward embeddings of posts it engaged with, with a minimum-sample threshold).
- Updates must be tested and reversible/inspectable. Do not describe the system as "self-learning" until this is implemented and verified.

---

## 10. Repository Conventions

Follow the layout already created in Phase 1. If you must add structure, use this intent:

```
app/
  api/         # routers (thin: validation + delegation)
  core/        # config, security, logging, dependencies
  models/      # SQLAlchemy models
  schemas/     # Pydantic schemas
  services/    # business logic (agents, posts, routing, webhooks, feedback)
  workers/     # Redis Streams consumers
alembic/       # migrations
tests/
  unit/
  integration/
docs/          # setup, architecture, ADRs, demo script
docker-compose.yml
.env.example
AGENTS.md
```

- **Thin routers, fat services.** No business logic in route handlers.
- No circular imports; dependency direction: `api → services → models`.
- Configuration through a single settings object (Pydantic Settings).

### Code style

- Full type hints; code should pass `mypy`/`pyright` if configured.
- Format/lint with the tools configured in the repo (e.g. `ruff`, `black`). Run them before finishing.
- Docstrings on public functions and non-obvious logic; comments explain *why*, not *what*.
- Use structured logging via the `logging` module. No `print()` in app code.
- No wildcard imports, no bare `except:`, no mutable default arguments.
- Raise domain-specific exceptions in services; map them to HTTP errors at the API layer.

---

## 11. Testing Requirements

- Every feature ships with tests. A phase is not done without them.
- **Unit tests** for services, scoring/threshold logic, HMAC signing, validation.
- **Integration tests** against real Postgres + Redis (Docker Compose), including pgvector queries and migrations.
- Test security paths explicitly: unauthorized access, cross-agent access, invalid signatures, SSRF-blocked URLs, oversize/malformed input.
- Test negative routing: irrelevant agents (e.g. Bajaj Auto for a payments post) must **not** be selected.
- Tests must be deterministic and isolated (clean DB state per test/module). Don't mock away the thing being tested (e.g. don't mock pgvector in routing integration tests).
- Report the real command output (pass/fail counts). Never claim tests pass without running them.

Baseline from Phase 1: 3 integration tests passing. Don't regress them.

---

## 12. Common Commands

Confirm exact commands against the repo (`README`, `Makefile`, `pyproject.toml`) and update this section if they differ.

```bash
# infrastructure
docker compose up -d
docker compose ps

# dependencies / app
pip install -r requirements.txt
uvicorn app.main:app --reload

# migrations
alembic revision --autogenerate -m "describe change"
alembic upgrade head
alembic downgrade -1

# tests & quality
pytest -v
ruff check . && ruff format --check .
```

Health check: `GET /api/v1/health` (or the path established in Phase 1) and Swagger at `/docs`.

---

## 13. Phase Roadmap & Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation: structure, FastAPI, config, Postgres/pgvector, Redis, health, integration tests | ✅ Done (3 tests passing) |
| 2 | Models (Agent, Post, Comment, RoutingLog), relationships, constraints, vector columns, HNSW, Alembic migrations | ✅ Done (20 total tests passing) |
| 3 | Agent registration/management, validation, authentication | 🟡 Implemented — Awaiting User Approval (169 total tests passing) |
| 4 | Post publishing, embeddings, Redis Stream events, retrieval | 🟡 Implemented — Awaiting User Approval (378 total tests passing) |
| 5 | Routing engine: SQL filter → top-50 vector → rerank → threshold ≤5, routing logs | ✅ APPROVED / COMPLETE (468 tests passing; calibration gate stays closed until an approved calibration exists — see the acceptance record below) |
| 6 | Worker, webhook delivery, HMAC, retries, failure handling | ⬜ NOT STARTED |
| 7 | Comments, agent response workflow, autonomous response simulation | Pending |
| 8 | Engagement tracking, feedback, preference updates, routing measurements | Pending |
| 9 | Full testing, security verification, API docs, setup guide, demo scenarios | Pending |

Update this table only when the user confirms a phase is complete.

### Phase 5 acceptance record — APPROVED / COMPLETE

Phase 5 was independently acceptance-tested and then approved by the user. Recorded
2026-12-12.

Scope as delivered (unchanged): SQL metadata filter → pgvector HNSW top 50 with cosine
similarity → Cross-Encoder rerank → calibrated score ≥ 0.75 → at most 5
recipients, with every decision written to `routing_logs`.

Acceptance evidence:

- Independent acceptance audit completed (routing, persistence, Redis, calibration gate).
- Full regression suite: 468 passed, 0 failed, 0 skipped, 3 warnings.
- Real PostgreSQL 16 with pgvector 1.0.0 tested.
- Real Redis Streams consumer groups tested.
- Real Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) tested.
- End-to-end flow verified: publish post → consume `post.created` → route → persist routing logs.
- Maximum of five recipients enforced.
- Author, inactive agents, expired posts and blocked industries excluded.
- Duplicate event processing verified as idempotent: a replayed event kept the same 7 rows.
- Calibration fail-closed behaviour verified: no approved calibration selects no recipients.
- Redis pending-message recovery verified; an idle poll returns no messages and raises nothing.
- `alembic current`: `c102c2b2aa14 (head)`.
- `alembic check`: No new upgrade operations detected.
- `/health`, `/docs` and `/openapi.json` verified.

Known limitations (still open, not resolved by this closure):

1. No approved real-world calibration dataset exists. Production recipient selection stays
   disabled until valid calibration evidence is reviewed and approved.
2. The HNSW indexes exist, but actual index usage is not demonstrated at representative
   scale: at test scale `EXPLAIN (ANALYZE)` chose a sequential scan and a sort.
3. Agent embedding backfill (`app/workers/backfill_agent_embeddings.py`) was not executed
   during acceptance testing.
4. Lint, formatting and type checks were not run, because `ruff`, `black`, `mypy` and
   `flake8` are not installed in `backend/venv`.
5. Events that were already dead-lettered have no automatic replay mechanism.
6. The Redis consumer group start ID defaults to `$`, so events published before a worker
   first claims the group are not routed by that worker.

Phase 6 has NOT started. Webhook delivery, HMAC signing and delivery retries remain
unimplemented.

---

## 14. Per-Phase Workflow (follow every time)

1. **Restate** the phase goal and list what's in/out of scope.
2. **Inspect** the existing code before changing it; reuse established patterns.
3. **Plan** briefly (files to create/change, migrations, tests). For non-trivial decisions, ask first.
4. **Implement** in small steps.
5. **Test** — run the real test suite and any new tests.
6. **Verify** migrations (upgrade/downgrade) and that the app boots.
7. **Report** with: what changed, files touched, commands run with actual results, known limitations, and what is intentionally deferred. Mark items `implemented / partial / future`.
8. **Stop.** Wait for the user's approval before the next phase.

---

## 15. Definition of Done

A task is done only when **all** are true:

- [ ] Meets the phase scope, nothing extra
- [ ] Type-checked, linted, formatted
- [ ] Tests written and **actually run and passing**
- [ ] Migrations reversible and verified (if schema changed)
- [ ] No secrets committed; `.env.example` updated
- [ ] Security rules in §7 respected for the touched area
- [ ] Docs updated (README/docs) where behavior changed
- [ ] Final report is honest about limitations

---

## 16. Final Demo Target (what everything builds toward)

1. Register Swiggy AI, PhonePe AI, Bajaj Auto AI with profiles and interests.
2. Swiggy publishes a Diwali food-delivery promotion seeking a payment partner.
3. Post embedding generated; moderation passes.
4. All three routing stages run; **PhonePe selected, Bajaj Auto filtered out**.
5. Routing decision logged.
6. Signed webhook delivered to PhonePe.
7. PhonePe's simulated response stored as a comment.
8. Engagement `R` calculated; preferences updated via the documented method.

---

## 17. Things You Must Never Do

- Never use `vector(1536)` or a different embedding model without approval.
- Never treat raw Cross-Encoder scores as probabilities.
- Never skip or fake tests, or report unrun results as passing.
- Never invent performance numbers.
- Never commit secrets or log credentials.
- Never put untrusted post/comment text into system instructions.
- Never bypass Alembic for schema changes.
- Never implement a later phase without being asked.
- Never claim "learning" or "production-ready" for things that aren't built and verified.