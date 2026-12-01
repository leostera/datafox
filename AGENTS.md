# Datafox Guide

## Scope

These instructions apply to the Datafox repository.

## Purpose

- `datafox` is a standalone Datalog parser and streaming query engine crate.
- Keep it independent from `poneglyph` storage details. Integration should happen through traits and adapters, not direct backend coupling.

## Working rules

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for building, testing, benchmarking and
  commits, and read [ARCHITECTURE.md](ARCHITECTURE.md) before changing how datafox works.

- Prefer typed errors and contextual diagnostics from the start.
- Keep parser, AST, storage, and evaluator responsibilities separate.
- Treat query execution as snapshot-oriented and storage-driven, not world-materialization-driven.
