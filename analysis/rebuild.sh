#!/bin/sh
# Rebuild every result, table and figure of the report from the archive in data/runs (about five hours on a 16-core laptop).
set -e
cd "$(dirname "$0")/.."
uv run python -m analysis.analyse data/runs results
uv run python -m analysis.levels data/runs results
uv run python -m analysis.convergence results
uv run python -m analysis.prediction results
uv run python -m analysis.deciding results
uv run python -m analysis.heldout results
uv run python -m analysis.ablation data/runs results
uv run python -m analysis.behaviour results
uv run python -m analysis.cost results
uv run python -m analysis.sized results
uv run python -m analysis.scale results
uv run python -m analysis.contamination data/runs results
uv run python -m analysis.footprint data/runs results
uv run python -m analysis.tables results results/tables
uv run python -m analysis.figures results results/figures
