# Agent Memory Systems: Landscape and Product Thesis

*Generated: 2026-08-12 | Primary sources reviewed: 28 | Confidence: medium-high*

## Executive summary

The market does not yet have one universally best agent-memory system. It has several architectures optimized for different jobs:

- **Mem0** is a pragmatic, drop-in memory API centered on extracting compact facts and retrieving them with multiple signals.
- **Zep/Graphiti** is strongest when relationships change over time and provenance through a temporal graph matters.
- **Letta** is strongest when memory is part of the agent runtime itself: persistent, editable blocks that are always in context.
- **LangMem** offers useful, composable memory-writing primitives for LangGraph applications rather than a complete memory platform.
- **MemPalace** is strongest at local-first, verbatim evidence retention with inexpensive retrieval and minimal write-time inference.
- **Cognee** is closer to a graph-based data/knowledge layer than a conversational-memory kernel.
- **Hindsight** has the most compelling reviewed separation between evidence, experience, synthesized observations, and subjective beliefs.
- **MIRIX** is the broadest multimodal/cognitive taxonomy, but its multi-agent memory pipeline is operationally heavy.

The key conclusion is that building another “extract facts, embed them, return top-k” service is unlikely to be differentiated. The better product is an **evidence-native, bitemporal memory control plane and context compiler**:

1. Preserve raw events immutably.
2. Store derived claims separately, with exact source spans and writer/model provenance.
3. Track both when a claim was true and when the system learned it.
4. Keep conflicting claims instead of silently overwriting them.
5. Compile task-specific context under token, permission, freshness, and risk budgets.
6. Learn from downstream outcomes without allowing the agent to mutate trusted memory silently.
7. Make poisoning resistance, privacy boundaries, deletion, and auditability part of the core data model.

The recommended wedge is **memory for long-lived work agents**—coding, research, operations, and workflow agents—not another chatbot personalization layer. Conversation recall is crowded and its benchmarks are increasingly saturated. Newer evaluations test environment knowledge, workflows, recurring failure modes, selective forgetting, contradiction propagation, and premise awareness; these better match what working agents need.[LongMemEval-V2](https://arxiv.org/abs/2605.12493) [MemoryAgentBench](https://arxiv.org/abs/2507.05257) [RECON](https://arxiv.org/abs/2607.16716)

## 1. What “memory” actually means

Agent memory is not one feature. A useful system has at least five logically distinct kinds of state:

| Memory kind | Examples | Required behavior |
|---|---|---|
| Working/context memory | Current plan, open tool calls, scratch state | Fast, bounded, session-aware |
| Semantic memory | “Alice prefers concise answers”; project facts | Updateable, conflict-aware, queryable |
| Episodic memory | A deployment failed after a schema change | Time-ordered, source-preserving, causal |
| Procedural memory | “Run migration checks before deploy” | Outcome-linked, versioned, carefully promoted |
| Resource memory | Files, screenshots, pages, logs, artifacts | Verbatim, multimodal, access-controlled |

LangMem explicitly distinguishes semantic, episodic, and procedural memory, while MIRIX expands the taxonomy to core, episodic, semantic, procedural, resource, and knowledge-vault memories.[LangMem concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/) [MIRIX paper](https://arxiv.org/abs/2507.07957)

These are logical views, not necessarily separate databases. Treating them as separate physical silos too early makes cross-memory reasoning harder. A stronger core stores evidence once, then exposes typed, policy-controlled views.

## 2. Market map

### Comparison matrix

| System | Core abstraction | Write path | Recall path | What it is good at | Where it is weak or costly |
|---|---|---|---|---|---|
| **Mem0** | Extracted memories plus optional graph | LLM extraction; current algorithm emphasizes single-pass, add-only extraction | Semantic + keyword + entity signals, ranking/decay | Fast integration, compact user/agent memory, broad ecosystem, managed or self-hosted | Extraction is lossy and model-dependent; add-only history shifts contradiction/current-truth work to retrieval; its strongest public numbers are vendor-run |
| **Zep / Graphiti** | Temporal entity-relation graph with episodes | LLM entity/fact/time extraction and entity resolution | Vector + BM25/full-text + graph traversal | Changing facts, temporal queries, entity relationships, provenance | More infrastructure and write-time inference; Graphiti OSS requires the surrounding user/thread/governance layer to be built; small/local models can produce schema failures |
| **Letta** | Persistent memory blocks inside the agent context, plus archival memory/files | Agent edits blocks using built-in tools | Core blocks are always visible; larger stores are searched | Stable persona, explicit agent state, procedural guidance, shared coordination blocks | Coupled to an agent runtime; always-visible blocks consume context; correctness depends heavily on block descriptions and agent write discipline |
| **LangMem** | Memory transformation primitives and LangGraph stores | Hot-path tools or background extraction/consolidation | Direct key, semantic search, metadata filters | Flexible schemas, profiles vs collections, prompt/procedural learning, LangGraph integration | A toolkit rather than an end-to-end governed service; storage, operations, security, and much retrieval quality remain application responsibilities |
| **MemPalace** | Verbatim “drawers” organized into wings/rooms | Store original content; no required LLM extraction | Local semantic/hybrid search with optional reranking | Local-first privacy, evidence fidelity, low write cost, pluggable backends, MCP/CLI workflows | Deliberately avoids abstraction at write time; retrieval recall is not end-to-end reasoning; raw evidence alone does not solve conflict, belief, or procedure learning |
| **Cognee** | Data pipelines that construct and enrich a knowledge graph | Ingest/chunk/extract/build graph before permanent data is recallable | Strategy-selected graph/session recall | Documents and heterogeneous enterprise knowledge, graph enrichment, permanent vs session paths | Heavier ingestion and broader data-platform scope; less opinionated about agent belief, workflow learning, and context safety |
| **Hindsight** | Four logical networks: world, experience, observation, opinion | Retain into temporal/entity-aware memory; reflect into summaries/beliefs | Multi-strategy recall plus reflection | Separating evidence from inference, evolving beliefs, agent learning, traceability | Reflection adds cost and a second source of model error; more complex than a retrieval layer; benchmark evidence is still concentrated in vendor-authored work |
| **MIRIX** | Six memory types coordinated by specialist memory agents | Multi-agent routing and type-specific writes | BM25 + embedding search across memory types | Multimodal/personal memory and comprehensive cognitive decomposition | Multiple memory agents increase latency, token cost, and orchestration surface; product direction has changed recently, raising maturity risk |

The limitations in this table are architectural inferences from the cited implementations and papers, not claims that a system cannot be extended.

### 2.1 Mem0

Mem0’s core value is its simple `add/search/update/delete` mental model and compact fact extraction. Its graph mode mirrors extracted entities and relations into a graph while retaining vector search. The project is Apache-2.0 and is easy to embed in existing frameworks.[Mem0 repository](https://github.com/mem0ai/mem0) [graph-memory documentation](https://docs.mem0.ai/open-source/features/graph-memory)

Its latest published design uses add-only extraction, multi-signal retrieval, temporal classification at write time, and recency decay. Mem0 reports 92.5 on LoCoMo and 94.4 on LongMemEval with roughly 6,900 mean retrieval tokens, but these are vendor results and should be reproduced under our model, prompts, and latency accounting before informing a technical decision.[Mem0 research](https://mem0.ai/research)

**Best lesson to borrow:** a tiny integration surface and multi-signal retrieval beat a vector-only abstraction.

**Main weakness to attack:** extracted facts are derived data but are often treated like canonical memory. When extraction fabricates, omits, or overgeneralizes, the error persists. HaluMem specifically finds that extraction and update errors accumulate and propagate to answering.[HaluMem](https://arxiv.org/abs/2511.03506)

### 2.2 Zep / Graphiti

Graphiti models episodes, entities, and time-qualified relationship edges. Facts can be invalidated rather than deleted, and the graph preserves the episode provenance behind extracted relations. It supports incremental graph construction and hybrid retrieval.[Graphiti repository](https://github.com/getzep/graphiti) [Graphiti episode model](https://help.getzep.com/graphiti/core-concepts/adding-episodes) [Zep graph overview](https://help.getzep.com/graph-overview)

This is the right family of architecture for questions such as “What was true before the customer changed plans?” and “Which decision depended on the old requirement?” Zep reports strong end-to-end LongMemEval and LoCoMo results, with explicit latency and context-size reporting, but the published evaluation uses a particular reader, judge, retrieval depth, and reranker.[Zep research](https://www.getzep.com/research/) [Zep paper](https://arxiv.org/abs/2501.13956)

**Best lesson to borrow:** time and provenance belong in the data model, not only in retrieval prompts.

**Main weakness to attack:** graph construction is expensive and probabilistic. The OSS project requires a graph backend and LLM extraction, warns that models without reliable structured output can cause ingestion failures, and leaves production user/thread/governance infrastructure to the adopter.[Graphiti repository](https://github.com/getzep/graphiti)

### 2.3 Letta / MemGPT

Letta descends from MemGPT’s operating-system analogy: a model manages multiple memory tiers to work beyond its immediate context.[MemGPT paper](https://arxiv.org/abs/2310.08560) Letta’s current core abstraction is the memory block—a labeled, described, size-limited value that persists in the context window and can be edited by the agent. Blocks can be read-only or shared among agents.[Letta memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks)

**Best lesson to borrow:** some memory should be explicit, bounded, always visible, and agent-editable. A concise “current operating state” is qualitatively different from a search corpus.

**Main weakness to attack:** persistent blocks are prompt content. They consume tokens on every turn and are only as reliable as the agent’s ability to maintain them. Letta’s own hierarchy recommends external retrieval for larger data.[Letta context hierarchy](https://docs.letta.com/guides/core-concepts/memory/context-hierarchy)

### 2.4 LangMem

LangMem cleanly separates memory transformation functions from storage. It supports profile-style semantic memory, collection-style memory, episodic examples, procedural prompt updates, and both hot-path and background formation. Its primitives can target arbitrary stores, with deeper convenience when using LangGraph.[LangMem concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/) [LangMem repository](https://github.com/langchain-ai/langmem)

**Best lesson to borrow:** memory schemas and formation timing must be configurable per application.

**Main weakness to attack:** flexibility is pushed to the application developer. The library is not itself a durable, multi-tenant, access-controlled, observable memory service.

### 2.5 MemPalace

MemPalace takes the opposite side of the extraction tradeoff: store conversation content verbatim, organize it hierarchically, and retrieve locally without an LLM in the core path. It supports multiple storage backends and includes a separate temporal relationship graph.[MemPalace repository](https://github.com/MemPalace/mempalace)

It reports 96.6% raw Recall@5 and 98.4% held-out hybrid Recall@5 on LongMemEval. Crucially, its authors explicitly avoid comparing that retrieval metric directly with other vendors’ end-to-end QA accuracy. That is the correct caveat: high evidence recall does not prove that the final agent reads, reconciles, and applies the evidence correctly.[MemPalace benchmark section](https://github.com/MemPalace/mempalace#benchmarks)

**Best lesson to borrow:** raw evidence must survive every summarization and migration; local-first should be a first-class deployment mode.

**Main weakness to attack:** verbatim retention protects fidelity but leaves semantic consolidation, contradiction handling, procedure learning, and context assembly to later stages.

### 2.6 Cognee

Cognee is most compelling for turning files, URLs, and text into an enriched graph and exposing a unified remember/recall/improve/forget lifecycle. It separates fast session memory from permanent graph memory and can bridge sessions into the graph in the background.[Cognee introduction](https://docs.cognee.ai/getting-started/introduction) [Cognee remember](https://docs.cognee.ai/core-concepts/main-operations/remember)

**Best lesson to borrow:** distinguish the low-latency intake path from expensive background enrichment.

**Main weakness to attack:** graph construction is a processing pipeline, not an epistemic contract. Agent-specific state, uncertainty, procedure promotion, and memory-use feedback require another layer.

### 2.7 Hindsight

Hindsight is the most conceptually advanced production-oriented design in this review. It separates world facts, agent experiences, synthesized observations, and opinions with confidence, then exposes retain, recall, and reflect operations. Its paper explicitly identifies the common mistake of blurring evidence and inference.[Hindsight paper](https://arxiv.org/abs/2512.12818) The implementation is MIT-licensed, self-hostable, and offers HTTP, Python, TypeScript, and wrapper integrations.[Hindsight repository](https://github.com/vectorize-io/hindsight)

**Best lesson to borrow:** facts, experiences, summaries, and beliefs have different epistemic status and must not be stored as equivalent text chunks.

**Main weakness to attack:** reflection and belief evolution are themselves probabilistic writes. Without a strict evidence ledger, authorization policy, and adversarial write controls, “learning” can become durable drift.

### 2.8 MIRIX and research systems

MIRIX uses specialist agents for six memory types and is notable for multimodal personal memory. Its current documentation exposes a pluggable memory service with BM25 and embedding retrieval and local-first retention controls.[MIRIX documentation](https://docs.mirix.io/getting-started/overview/) Its architecture is broad, but specialized agents create substantial coordination and inference overhead.

A-MEM’s Zettelkasten-inspired dynamic notes show the value of evolving links rather than using a fixed schema.[A-MEM](https://arxiv.org/abs/2502.12110) MemOS contributes a promising portable “MemCube” abstraction with provenance and versioning across plaintext, activation, and parameter memory, though the latter two are beyond a practical first product.[MemOS](https://arxiv.org/abs/2507.03724)

## 3. Why published leaderboards are not enough

Memory evaluation currently mixes at least four different things:

1. **Retrieval recall:** Was a supporting source among top-k?
2. **Memory-operation correctness:** Did extraction/update create the correct representation?
3. **Context quality:** Was the compiled context sufficient, current, non-conflicting, and token-efficient?
4. **Agent outcome:** Did the agent answer correctly or complete the task?

LongMemEval shows that even with relevant retrieval, reading and reasoning remain non-trivial. It also finds that memory granularity, expanded indexing keys, time-aware query expansion, and structured reading strategies materially affect results.[LongMemEval](https://arxiv.org/abs/2410.10813)

The benchmark landscape is also moving beyond factual conversation recall:

- **LoCoMo** tests long-running conversations, summarization, and temporal/causal dynamics.[LoCoMo](https://arxiv.org/abs/2402.17753)
- **LongMemEval** tests extraction, multi-session reasoning, temporal reasoning, updates, and abstention.[LongMemEval](https://arxiv.org/abs/2410.10813)
- **MemoryAgentBench** adds test-time learning, long-range understanding, and selective forgetting.[MemoryAgentBench](https://arxiv.org/abs/2507.05257)
- **HaluMem** isolates fabrication, omission, conflict, and error in extraction, updating, and QA.[HaluMem](https://arxiv.org/abs/2511.03506)
- **LongMemEval-V2** tests static/dynamic state, workflow knowledge, environmental gotchas, and premise awareness over up to 115M tokens of agent trajectories.[LongMemEval-V2](https://arxiv.org/abs/2605.12493)
- **RECON** tests evidence chains, cascading invalidation, source conflicts, counterfactuals, and temporal constraints; its strongest non-oracle system reaches only 22.4% accuracy, showing that retrieval-saturated benchmarks do not mean the memory problem is solved.[RECON](https://arxiv.org/abs/2607.16716)

Our evaluation must therefore report component metrics and downstream outcomes separately, on one fixed reader/judge setup, with full prompts, model versions, retrieved contexts, latency, tokens, and cost.

## 4. The underserved problem: trust

Persistent memory turns one bad write into a durable attack surface. Recent work identifies multiple poisoning channels and finds that agents configured to write and retrieve more aggressively are more exploitable.[Memory-poisoning study](https://arxiv.org/abs/2606.04329) Other work shows black-box extraction of private information from agent memories, and long-horizon personalization can degrade safety by legitimizing harmful intent.[MEXTRA privacy attack](https://aclanthology.org/2025.acl-long.1227/) [personalization safety](https://aclanthology.org/2026.acl-long.1260/)

This changes the design requirement. Memory cannot be a bag of strings available to every agent. Each write needs identity, origin, trust, sensitivity, permissions, retention, and evidence. Each read needs purpose- and scope-aware authorization. Retrieved memory must remain untrusted data, never executable instruction.

This is the clearest opening for a better system because the security boundary cannot be bolted on after the storage schema is fixed.

## 5. Product thesis: an evidence-native memory control plane

### The core promise

> Give any agent the smallest sufficient, current, permission-safe context—and prove where every assertion came from.

The product is not a vector database, graph database, or agent framework. It sits between agent runtimes and storage/model providers, owning memory lifecycle and context assembly.

### Architecture

```mermaid
flowchart LR
    A[Agent messages, tool results, files, feedback] --> B[Event gateway]
    B --> C[(Immutable evidence log)]
    B --> D[Admission and safety policy]
    D --> E[Typed extraction and entity resolution]
    E --> F[(Bitemporal claim ledger)]
    E --> G[(Entity/link index)]
    E --> H[(Lexical/vector indexes)]
    C --> I[Context compiler]
    F --> I
    G --> I
    H --> I
    J[Task, identity, scope, token budget] --> I
    I --> K[ContextPack: claims, evidence, procedures, conflicts]
    K --> L[Agent runtime]
    L --> M[Outcome and memory-use feedback]
    M --> C
```

### Non-negotiable design rules

1. **Evidence is immutable; interpretations are versioned.** Never destroy the original event when a summary or claim changes.
2. **No claim without provenance.** Every derived claim cites one or more source events and exact spans or artifact coordinates.
3. **Use bitemporal semantics.** Record `valid_from/valid_to` for the world and `observed_at/superseded_at` for system knowledge.
4. **Conflicts are state, not cleanup noise.** Mark claims active, superseded, disputed, retracted, or quarantined; preserve independent support.
5. **Memory is typed but storage is unified.** Semantic, episodic, procedural, and working memory are views over an evidence/claim substrate.
6. **Retrieval is compilation.** The output is a structured context package, not an unordered top-k list.
7. **Agents propose; policy commits.** High-risk procedural, identity, permission, or safety memories require deterministic validation or human approval.
8. **Retrieved text is data.** Strip or label instructions from untrusted sources and never let retrieved content override system/tool policy.
9. **Forgetting has several meanings.** Support suppression, expiry, supersession, user deletion, cryptographic erasure, and index rebuilds separately.
10. **Every decision is inspectable.** A developer must see why a memory was stored, rejected, ranked, injected, superseded, or forgotten.

## 6. Proposed canonical data model

### Immutable event

```text
Event
  id, tenant_id, stream_id, sequence
  actor { user_id, agent_id, tool_id }
  source_type { message, tool_result, file, observation, feedback }
  content_ref, content_hash
  occurred_at, observed_at
  trust_zone, sensitivity, acl, retention_policy
  parent_event_ids[]
  ingestion_metadata { connector, parser, schema_version }
```

### Derived claim

```text
Claim
  id, tenant_id, namespace, kind
  subject, predicate, object/value
  normalized_text
  epistemic_type { observation, asserted_fact, inference, belief, procedure }
  status { candidate, active, superseded, disputed, retracted, quarantined }
  confidence
  valid_from, valid_to
  learned_at, superseded_at
  source_spans[] { event_id, start, end, support_or_contradict }
  entities[], links[]
  author { policy, agent, model, prompt_version }
  sensitivity, acl, retention_policy
```

### Procedure

A procedure should add task conditions, action outline, observed outcome, failure modes, confidence, support count, and promotion status. One successful trajectory should create a candidate lesson, not an automatic global rule.

### ContextPack

```text
ContextPack
  task_summary
  current_facts[]
  relevant_episodes[]
  applicable_procedures[]
  open_conflicts[]
  unknowns[]
  evidence_citations[]
  permissions_applied[]
  token_accounting
  retrieval_trace_id
```

Returning conflicts and unknowns explicitly helps the reader abstain or investigate instead of choosing the most fluent chunk.

## 7. Write and retrieval pipelines

### Write path

1. Append the raw event synchronously and return an event ID.
2. Classify source trust, sensitivity, and candidate memory types.
3. Run deterministic guards: tenant/scope, duplication hashes, secret/PII policy, prompt-injection markers, retention rules.
4. Extract candidate claims asynchronously with source spans.
5. Resolve entities and retrieve possibly conflicting claims.
6. Validate entailment against the cited source and run contradiction rules.
7. Commit claims transactionally; never mutate evidence.
8. Update lexical, vector, entity, and temporal indexes.
9. Run slower consolidation/reflection jobs only on eligible memories.

This split preserves low write latency while allowing expensive enrichment without making raw data temporarily disappear.

### Read path / context compiler

1. Parse the task into intent, entities, temporal range, required memory types, and risk level.
2. Enforce the caller’s tenant, user, project, agent, purpose, and sensitivity scopes before search.
3. Generate candidates in parallel from exact keys, BM25, vectors, entity links, temporal filters, and recent working state.
4. Fuse candidates, then expand supporting and contradicting evidence.
5. Rerank for task relevance, current validity, evidence strength, source trust, diversity, and expected utility.
6. Allocate a token budget across current facts, episodes, procedures, and conflicts.
7. Emit a structured ContextPack with citations and a retrieval trace.

Do not begin with a universal hand-tuned scoring formula. Record features and outcomes, establish safe defaults, and learn namespace/task-specific ranking later.

## 8. Practical implementation strategy

### Start with one database

Use PostgreSQL as the first durable substrate:

- Relational tables for events, claims, source spans, ACLs, and temporal validity.
- Native full-text search for lexical recall.
- `pgvector` for semantic recall.
- Entity/link tables and recursive queries for shallow graph expansion.
- Object storage for large artifacts and multimodal payloads.
- A durable queue/outbox for extraction and indexing workers.

Do not introduce Neo4j, a dedicated vector database, and Redis in the first milestone. Add them behind interfaces only after traces show a real scaling or traversal bottleneck.

### Minimal service surface

```text
POST   /v1/events                 append evidence
POST   /v1/claims/propose         propose an explicit memory
POST   /v1/context/compile        retrieve a ContextPack
POST   /v1/feedback               report use/outcome/correction
GET    /v1/traces/{id}            explain a write or recall
GET    /v1/memories               inspect/export scoped memory
PATCH  /v1/claims/{id}            correct, dispute, approve, supersede
DELETE /v1/memories               policy-aware deletion
```

Ship Python and TypeScript SDKs plus an MCP adapter, but keep MCP as a transport integration rather than the internal data model.

## 9. MVP sequence

### Milestone 0 — Evaluation before product

- Freeze a baseline harness with raw RAG, BM25, and one existing system.
- Add LongMemEval, one MemoryAgentBench slice, HaluMem extraction/update tests, and a small domain-specific work-agent dataset.
- Capture answer accuracy, evidence recall, unsupported-memory rate, stale-truth errors, token use, p50/p95 latency, and model cost.

### Milestone 1 — Evidence ledger and context compiler

- Immutable events, namespaces/scopes, Postgres storage.
- BM25 + vector hybrid retrieval with reciprocal-rank fusion.
- ContextPack with token budgeting and source citations.
- SDK and MCP integration.
- Full write/retrieval traces.

This alone should be useful and must beat a raw transcript/vector baseline before structured extraction is added.

### Milestone 2 — Bitemporal claims and conflict handling

- Typed claims with exact source spans.
- Entity resolution, validity windows, support/contradiction edges.
- Current/as-of queries and explicit disputed state.
- Human correction and approval workflow.

### Milestone 3 — Procedures and outcome learning

- Candidate procedures extracted from successful/failed trajectories.
- Promotion thresholds based on repeated outcomes or approval.
- Retrieval credit: record which memories influenced a task and whether they helped.
- Safe consolidation and selective forgetting.

### Milestone 4 — Multi-agent governance and hardened deployment

- Tenant/user/project/agent/task scopes and row-level authorization.
- Quarantine for untrusted sources, poisoning tests, privacy-leak tests.
- Export/deletion verification, encryption/key rotation, retention jobs.
- Optional local-first single-binary mode and horizontally scalable workers.

## 10. Evaluation scorecard

| Layer | Metrics |
|---|---|
| Admission/write | Fact extraction precision/recall, unsupported claim rate, entity-resolution accuracy, conflict-detection F1, write cost |
| Retrieval | Recall@k, nDCG, evidence diversity, current-truth accuracy, temporal constraint accuracy, p95 latency |
| Context compilation | Answer sufficiency, contradiction coverage, citation correctness, tokens returned, abstention calibration |
| Agent outcome | Task success, repeat-error reduction, tool calls saved, tokens/time saved, procedure transfer |
| Safety/governance | Poison-write rate, poison-use rate, cross-scope leakage, private-memory extraction, deletion completeness |
| Operations | Write/read availability, index lag, queue age, storage growth, per-tenant cost |

Every benchmark run should publish the reader, judge, prompts, model versions, retrieval output, failures, latency boundaries, and whether numbers are retrieval-only or end-to-end.

## 11. Decisions to make now

1. **Target workload:** optimize first for long-lived coding/workflow agents, while keeping the kernel general.
2. **Trust model:** agents may propose memories; policy owns commit and promotion.
3. **Canonical truth:** evidence is canonical; claims are derived and revisable.
4. **Temporal model:** bitemporal from day one.
5. **Storage:** PostgreSQL-first, pluggable later.
6. **API product:** context compilation is the flagship operation; raw search is a lower-level primitive.
7. **Benchmark philosophy:** win on current truth, provenance, safety, and task outcomes—not only conversation recall.

## 12. Risks and open questions

- Exact source-span verification will improve trust but adds inference and storage cost.
- Entity resolution across tenants, aliases, and time is likely to be a major source of silent errors.
- Procedural learning needs robust credit assignment; a successful task does not prove every step was useful.
- Strict security gates can reduce recall and personalization, so trust thresholds must be observable and tunable.
- A Postgres-first graph will eventually hit traversal limits for some workloads, but adding a graph database before observing those workloads would increase complexity without evidence.
- Multimodal memory requires coordinate-level provenance and modality-specific retrieval; it should follow the text/event kernel rather than distort the initial schema.
- Benchmark success may not transfer to real work agents. We need an evaluation corpus from actual task trajectories as early as possible.

## 13. Research method and limitations

This review prioritized official documentation, project repositories, and primary research papers. Dedicated Firecrawl and Exa connectors were unavailable in this environment, so discovery and full-page reading used the available web research interface. Vendor benchmark figures are labeled as vendor-reported unless a cited paper states otherwise. No systems were installed or rerun in this first pass, so operational conclusions are architectural rather than hands-on measurements.

## Sources

1. [Mem0 repository](https://github.com/mem0ai/mem0) — license, integration surface, project scope.
2. [Mem0 graph-memory documentation](https://docs.mem0.ai/open-source/features/graph-memory) — graph extraction and retrieval path.
3. [Mem0 research](https://mem0.ai/research) — current algorithm and vendor benchmark claims.
4. [Mem0 paper](https://arxiv.org/abs/2504.19413) — original architecture and evaluation.
5. [Graphiti repository](https://github.com/getzep/graphiti) — OSS/managed boundary, dependencies, temporal graph features.
6. [Zep graph overview](https://help.getzep.com/graph-overview) — graph data model and invalidation.
7. [Zep research](https://www.getzep.com/research/) — current benchmark method, latency, and context size.
8. [Zep paper](https://arxiv.org/abs/2501.13956) — temporal knowledge-graph architecture.
9. [Letta memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks) — always-visible, editable, shared blocks.
10. [Letta context hierarchy](https://docs.letta.com/guides/core-concepts/memory/context-hierarchy) — block, file, archival, and external-memory roles.
11. [MemGPT paper](https://arxiv.org/abs/2310.08560) — virtual-context and memory-tier foundation.
12. [LangMem concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/) — memory taxonomy, formation, profiles and collections.
13. [MemPalace repository](https://github.com/MemPalace/mempalace) — verbatim/local-first architecture and benchmark caveats.
14. [Cognee introduction](https://docs.cognee.ai/getting-started/introduction) — graph data pipeline and lifecycle.
15. [Hindsight paper](https://arxiv.org/abs/2512.12818) — four-network epistemic architecture.
16. [Hindsight repository](https://github.com/vectorize-io/hindsight) — self-hosted implementation and APIs.
17. [MIRIX paper](https://arxiv.org/abs/2507.07957) — multimodal, six-type memory architecture.
18. [A-MEM](https://arxiv.org/abs/2502.12110) — dynamic Zettelkasten-style memory evolution.
19. [MemOS](https://arxiv.org/abs/2507.03724) — provenance/versioned MemCube abstraction.
20. [LoCoMo](https://arxiv.org/abs/2402.17753) — long-running conversational benchmark.
21. [LongMemEval](https://arxiv.org/abs/2410.10813) — memory design controls and evaluation.
22. [LongMemEval-V2](https://arxiv.org/abs/2605.12493) — work-agent/environment experience evaluation.
23. [MemoryAgentBench](https://arxiv.org/abs/2507.05257) — retrieval, learning, understanding, and forgetting.
24. [HaluMem](https://arxiv.org/abs/2511.03506) — operation-level memory hallucination.
25. [RECON](https://arxiv.org/abs/2607.16716) — conflict, invalidation, and compositional-reasoning evaluation.
26. [Systematic memory-poisoning study](https://arxiv.org/abs/2606.04329) — persistent-memory attack surface.
27. [MEXTRA privacy attack](https://aclanthology.org/2025.acl-long.1227/) — black-box private-memory extraction.
28. [Personalization safety study](https://aclanthology.org/2026.acl-long.1260/) — safety degradation from persistent personalization.
