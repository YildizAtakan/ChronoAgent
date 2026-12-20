# ChronoAgent

**Selective Agentic Reasoning and Institutional Skill Memory for Museum Date Normalization**

ChronoAgent converts free-text museum date strings (e.g., `"ca. 1760"`, `"1885, printed 1920"`, `"c. 1760; borders mid-1700s"`) into museum-specific `[begin, end]` year bounds—or routes ambiguous cases to human `review`.

## How It Works

1. **Stage 1 — Institutional Skill Memory (`template.py`, `induction.py`):**  
   Turns date text into typed templates, searches local-first (`Department -> Museum -> Pooled`), learns offset rules (`anchor + offset`), and accepts only when a 95% Wilson lower confidence bound clears `0.50`. Solves ~84% of records in ~0.1 ms with zero LLM calls.
2. **Stage 2 — Multi-Agent Specialist + Verifier-Arbiter (`agentic.py`, `validator.py`):**  
   Deferred hard cases go to two local **Gemma 4 12B** specialists (*Convention Specialist* and *Context Specialist* with split sub-clauses, PeriodO/metadata bounds, and artist lifespans), verified by deterministic Python checks (`validate_bounds`) and a selective *Arbiter* (only invoked on valid `> 5`-year disagreements).
3. **Reverse Catalog Auditing (`audit.py`):**  
   Runs Stage 1 in reverse with zero LLM calls to flag legacy database typos (`chronoagent audit`) and export human-readable museum style guides (`chronoagent rules`).

## Project Structure

- `src/chronoagent/` — Core Python package (pure Python 3.15 stdlib, zero external runtime dependencies)
  - `induction.py`, `template.py`, `memory.py` — Stage 1 rule induction & example retrieval
  - `agentic.py`, `agent.py`, `validator.py` — Multi-agent & single-agent pipelines + deterministic verifier
  - `audit.py`, `demo.py`, `parser.py`, `evidence.py`, `creators.py`, `ollama.py`, `evaluation.py`
  - `data/` — Dataset loading, cleaning, and expression-disjoint splits
- `scripts/` — Benchmark construction and evaluation scripts
- `tests/` — 129 unit, multi-agent, CLI, and invariant tests

## Quickstart

Requires **Python 3.15** (no external runtime dependencies).

```bash
# Run all 129 tests
PYTHONPATH=src python3 -m pytest tests -q

# Run the offline 5-pathway architecture demo (no Ollama required)
PYTHONPATH=src python3 -m chronoagent demo
```
