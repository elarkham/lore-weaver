# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LoreWeaver is a context-aware narrative translation pipeline for Asian web novels (Japanese, Korean). It uses LLMs to analyze chapter structure, build a persistent knowledge base of entities/vocabulary, and produce translations with accurate pronoun attribution — solving the core problem of dropped subjects in Japanese/Korean prose.

## Commands

```bash
# Setup
uv sync                    # Install dependencies and make `loreweaver` CLI available

# Full pipeline (scout + KB + context + batch translation)
loreweaver process <novel_dir> -f <from> -t <to>

# Analytical warmup only (scout + KB + context, no translation)
loreweaver warmup <novel_dir> -f <from> -t <to>

# Individual pipeline stages (for debugging)
loreweaver normalize <novel_dir> <chapter_id>
loreweaver scout <novel_dir> <chapter_id>
loreweaver loremaster <novel_dir> <chapter_id>
loreweaver contextgen <novel_dir> <chapter_id>
loreweaver translate <novel_dir> <chapter_id>     # Direct API, not batch

# Debugging tools
loreweaver sanitize-scout <novel_dir> <chapter_id> --diff
loreweaver prompt <novel_dir> <chapter_id> -o prompt.txt
loreweaver batch-monitor <novel_dir> --no-wait
loreweaver reset <novel_dir>                       # Destructive: deletes all generated files except source_html
```

There is no test suite. There is no linter configured.

## Architecture

### Pipeline Phases (Sequential)

```
source_html/ → normalize → normalized_html/
    → scout (LLM batch) → scout_reports/
    → scout_sanitizer (programmatic) → [in-memory cleaned report]
    → loremaster (programmatic) → knowledge_base/ + lore_maps/
    → context_gen (programmatic) → contexts/
    → translate (LLM batch) → translated_html/
```

Each phase depends on the previous. The CLI uses pull-based dependency resolution — running any stage auto-generates missing prerequisites. The KB chain is sequential: chapter N's KB requires chapter N-1's KB.

### Per-Novel Project Structure

Each novel directory (under `novels/`) contains:
- `config.json` — required; sets `source_language` (e.g. `"ja"`, `"ko"`), optional `glossary` and `attribute_overrides`
- `notes.txt` — optional; freeform project notes injected into translation prompt
- `source_html/` — input HTML files (`chapter_NNNN.html`)
- Generated directories: `normalized_html/`, `scout_reports/`, `knowledge_base/`, `lore_maps/`, `contexts/`, `translated_html/`, `.batch_state/`

Chapter files use zero-padded 4-digit IDs: `chapter_0001.html`, `scout_report_0001.json`, `kb_0001.json`, etc.

### Key Modules

- **`cli.py`** — Typer CLI app. Orchestrates the pipeline. Contains pull-based `_ensure_*` helpers that recursively resolve dependencies.
- **`normalizer.py`** — Adds sequential `p1`, `p2`, ... IDs to `<p>` tags. These IDs are the positional reference system used throughout the pipeline.
- **`scout.py`** — Submits chapters to Anthropic Batch API for analysis. Produces JSON scout reports with entity observations, glossary terms, and paragraph insights (speaker/subject/POV per `<p>` tag).
- **`scout_sanitizer.py`** — Multi-pass programmatic cleanup of raw scout reports. Filters invalid identifiers, deduplicates, extracts family names, reclassifies entities. Runs in-memory (raw reports stay untouched on disk).
- **`loremaster.py`** — Map-reduce accumulator. Merges scout report entities into a persistent `KnowledgeBase`. Each chapter gets its own KB snapshot (temporal isolation). Entity identifiers have weights and decay.
- **`context_gen.py`** — Synthesizes KB + lore map + sanitized scout report into a token-efficient `context.json`. Builds per-chapter dynamic glossary, entity map with gender, and paragraph hints (speaker/subject/POV local IDs).
- **`translator.py`** — Submits translation batch to Anthropic. Uses split prompt templates: `translator_static.jinja2` (cached via `cache_control`) + `translator_dynamic.jinja2` (per-chapter). Annotates HTML with `data-hint-speaker`, `data-hint-subject`, `data-hint-pov` attributes before sending.
- **`models.py`** — Pydantic models for `KnowledgeBase`, `KBEntity`, `KBIdentifier`.
- **`paths.py`** — `ProjectPaths` class centralizing all file path conventions.
- **`config.py`** — `AppSettings` (from `.env`: API keys) and `ProjectConfig` (from per-novel `config.json`).

### LLM Providers (`llm/`)

- **`AnthropicBatchProvider`** — Primary provider. Submits jobs to Anthropic Batch API, polls for completion, supports automatic crash recovery via state files in `.batch_state/`.
- **`OpenRouterProvider`** — Streaming provider using OpenAI-compatible API. Used as an alternative for scout reports.
- Both implement `LLMProvider` ABC with `process_jobs()` yielding `JobProgress` and `LLMResult`.

### Language Helpers (`language_helpers/`)

Factory pattern via `get_language_helper(code)`. Each helper provides language-specific operations: invalid identifier lists, generic titles, family name extraction, name normalization. Currently implemented for Japanese (`ja`) and Korean (`ko`).

### Prompt Templates (`prompts/`)

Jinja2 templates. `scout_prompt.jinja2` is the analytical prompt (large, ~27KB). Translation uses a two-part split: `translator_static.jinja2` is cached across chapters via Anthropic's `cache_control`, `translator_dynamic.jinja2` contains the per-chapter glossary, entity map, and annotated HTML.

## Key Design Concepts

- **Paragraph IDs as positional references** — All cross-phase data (scout observations, paragraph hints, entity references) key on `<p>` tag IDs (`p1`, `p2`, ...) for unambiguous alignment.
- **Pronoun hinting** — The most critical feature. Scout reports identify speaker/subject/POV per paragraph. These become `data-hint-*` attributes on HTML tags, telling the translator which character is speaking/acting so it uses correct pronouns.
- **Temporal isolation** — Each chapter's KB is a snapshot. Future content never leaks into past chapters. Entity decay prevents unbounded KB growth.
- **Scout reports are noisy by design** — The sanitizer handles cleanup programmatically. Raw reports on disk are never modified.
- **Config overrides** — `config.json` can override entity attributes (e.g., correcting gender) and add manual glossary entries. Applied during context generation.

## Models

Both scout and translation use `claude-sonnet-4-5-20250929` via the Anthropic Batch API. Model constants are in `scout.py` (`SCOUT_MODEL_NAME`) and `translator.py` (`TRANSLATOR_MODEL_NAME`).