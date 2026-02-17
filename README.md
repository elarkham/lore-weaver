# LoreWeaver

A context-aware translation pipeline for Japanese and Korean web novels. Instead of naively feeding chapters to an LLM, LoreWeaver treats translation as an NLP pipeline — analyzing chapter structure, building a persistent knowledge base, and constructing per-chapter context that gives the translator accurate entity references, glossary consistency, and pronoun attribution.

The core problem it solves: Japanese and Korean constantly drop subjects and speakers. Naive LLM translation misattributes dialogue, swaps character genders mid-conversation, and loses track of who's doing what. LoreWeaver's pronoun hinting system tells the translator exactly which character is speaking, being referenced, or holding the POV in every paragraph.

## Background

I built this project as a way to get more hands-on experience with LLMs — not just calling APIs, but designing systems around them. The translation problem turned out to be a great fit: it's complex enough that you can't just throw text at a model and get good results, but structured enough that you can break it into well-defined pipeline stages. Most of the architecture and code was developed with LLM assistance (Claude, specifically), which made it a nice feedback loop of using the tools to build a tool that uses the tools.

## How It Works

The pipeline has three phases, each building on the last:

### Phase 1: Scout Analysis

Each chapter is analyzed in isolation by an LLM, producing a structured JSON scout report containing:
- Entity identification (characters, organizations, locations) with exact positional references to `<p>` tag IDs
- Speaker/subject/POV attribution per paragraph
- Glossary terms and vocabulary

Scout reports are intentionally noisy — a programmatic sanitizer cleans them up without modifying the raw files on disk.

### Phase 2: Knowledge Base Construction

Scout reports are processed sequentially through a map-reduce accumulator that builds a persistent knowledge base:
- Entities are consolidated, merged, and tracked across chapters
- Each chapter gets its own KB snapshot (temporal isolation — future content never leaks into past chapters)
- Entity identifiers have weights and a decay function so characters that fall out of relevance naturally fade
- A "lore map" tracks which KB entities appear in each chapter

### Phase 3: Context Construction & Translation

The KB, lore map, and sanitized scout report are synthesized into a token-efficient context file per chapter. This context:
- Builds a dynamic glossary of only the terms appearing in that chapter
- Maps local entity IDs to canonical references with gender attributes
- Injects `data-hint-speaker`, `data-hint-subject`, and `data-hint-pov` attributes directly into the HTML

The annotated HTML and context are fed into a two-part translation prompt (static system prompt cached across chapters + dynamic per-chapter content) and submitted via the Anthropic Batch API.

## Setup

Requires Python 3.9+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/elarkham/lore-weaver.git
cd lore-weaver
uv sync
cp .env.example .env
# Fill in your API keys in .env
```

## Usage

### Setting Up a Novel Project

Create a directory under `novels/` with a `config.json`:

```json
{
  "source_language": "ja",
  "glossary": {},
  "attribute_overrides": {}
}
```

Place your source HTML files in `novels/<your-novel>/source_html/` as `chapter_0001.html`, `chapter_0002.html`, etc. The HTML should have content in `<p>` tags (the normalizer will handle assigning IDs).

### Running the Pipeline

```bash
# Full pipeline: analyze + translate chapters 1-50
loreweaver process novels/my-novel -f 1 -t 50

# Analytical warmup only (scout + KB + context, no translation)
loreweaver warmup novels/my-novel -f 1 -t 50

# Monitor a running batch translation
loreweaver batch-monitor novels/my-novel
```

### Debugging Individual Stages

Each pipeline stage can be run independently. Missing dependencies are auto-generated:

```bash
loreweaver normalize novels/my-novel 42       # Normalize HTML
loreweaver scout novels/my-novel 42           # Generate scout report
loreweaver loremaster novels/my-novel 42      # Build KB for chapter
loreweaver contextgen novels/my-novel 42      # Generate context
loreweaver translate novels/my-novel 42       # Translate single chapter (direct API)
loreweaver sanitize-scout novels/my-novel 42 --diff   # Debug scout sanitization
loreweaver prompt novels/my-novel 42 -o prompt.txt    # Export translation prompt
```

### Project Configuration

The `config.json` in each novel directory supports:

- **`source_language`** (required) — ISO 639-1 code (`"ja"` or `"ko"`)
- **`glossary`** — Manual translation overrides: `{"異世界": "another world"}`
- **`attribute_overrides`** — Fix entity attributes by canonical reference: `{"Haruto": {"gender": "male"}}`

An optional `notes.txt` file in the novel directory provides freeform context injected into the translation prompt (e.g., series-specific conventions or tone guidance).

## Cost

Translation runs through the Anthropic Batch API at a 50% discount. Rough estimate is ~$0.06 per chapter, so a 900-chapter novel runs about $54.

## Supported Languages

- Japanese (`ja`)
- Korean (`ko`)

Adding a new language requires implementing a `LanguageHelper` subclass in `src/loreweaver/language_helpers/` with language-specific name parsing, invalid identifier lists, and title/honorific handling.

## License

[MIT](LICENSE)
