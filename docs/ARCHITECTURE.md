# Architecture (stub)

Planned modules:

- `protocol`: wire messages exchanged over the local socket.
- `server`: socket listener and client sessions.
- `conversation`: turn state, history and cancellation.
- `fastpath`: model-free handling of simple commands.
- `agent`: the model/tool round loop.
- `llm`: model clients and routing between local and remote.
- `prompt`: system prompt and per-turn context assembly.
- `tools`: tool definitions and execution.
- `memory`: persisted notes and facts.
- `safety`: action tiers and confirmation handling.
- `config`: configuration loading.
- `telemetry`: tracing setup.
