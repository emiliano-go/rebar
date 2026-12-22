# Architecture

The system has four layers.

## 1. Client
The HTTP client sends turns to the API and renders answers. It never reads
the archive directly.

## 2. API
The API authenticates the caller, applies the workspace policy, and hands
the turn to the engine. It also serves metrics and the trace.

## 3. Engine
The engine routes a turn with deterministic rules first. The routing layer
returns either a tool plan or an abstention with an offer. The tools layer
executes the plan against the registry; records live in SQLite archives.

## 4. Storage
Each workspace has a data root: SQLite for records, a document archive for
ingested files, and a log directory. Nothing is shared between workspaces
unless the policy says so.

## Failure behaviour
Every layer fails closed: a missing tool is an abstention, never a guess. A
tool error is reported with its phase and is retried only when idempotent.
