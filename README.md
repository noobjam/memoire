# Memoire

I'm building Memoire as a provider-independent memory runtime for long-lived AI agents.
I want an agent to carry useful experience across sessions, SDKs, and model providers
without reducing memory to a bag of embedded text.

## What I'm building

I'm designing Memoire around the full agent lifecycle:

```text
observe an agent event
  -> recall relevant experience and due intentions
  -> compile bounded context for the next model call
  -> observe tool and task outcomes
  -> retain feedback for later evaluation and improvement
```

I keep the core independent of agent frameworks and model vendors. I plan to connect it
to custom Python loops, agent SDKs, hosted models, local models, and remote clients through
small adapters around stable JSON-compatible contracts.

I am treating raw events as evidence. I will keep summaries, inferred facts, and learned
procedures traceable to that evidence instead of silently replacing it.

## Current state

I'm at the initial implementation stage. I have established the Python package, its
development checks, and an executable format for memory-evaluation scenarios. The memory
runtime itself is not usable yet.

## Development

I use Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/) for dependency and
environment management.

```bash
uv sync --all-groups
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

## License

I have not selected an open-source license yet. Until I add one, I retain the standard
copyright rights to this repository's contents.
