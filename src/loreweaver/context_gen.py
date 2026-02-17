# src/loreweaver/context_gen.py
import json
from pathlib import Path
from rich import print
from typing import Dict, List, Optional, Any, Set
from collections import defaultdict

from loreweaver.config import ProjectConfig
from loreweaver.language_helpers import get_language_helper
from loreweaver.scout_sanitizer import load_and_sanitize_scout_report

from .paths import ProjectPaths

# --- Helper Functions ---

def _load_json_file(path: Path) -> dict:
    """A robust helper to load a JSON file, with clear error handling."""
    if not path.exists():
        raise FileNotFoundError(f"Required file for context generation not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _build_chapter_glossary(kb: dict, chapter_text: str, project_config: ProjectConfig) -> dict:
    """
    Scans the chapter text against the master KB glossary and creates a smaller,
    chapter-specific glossary of only the terms that appear in this chapter.
    Applies manual glossary overrides from project config.
    """
    chapter_glossary = {}
    kb_glossary = kb.get("glossary", {})

    # First pass: build from KB
    for source_term, entry in kb_glossary.items():
        if source_term in chapter_text:
            if translation := entry.get("translation"):
                if entry.get("is_global"):
                    chapter_glossary[source_term] = translation

    # Second pass: apply overrides from config
    for source_term, override_translation in project_config.glossary.items():
        # Only add if the term appears in the chapter
        if source_term in chapter_text:
            if source_term in chapter_glossary:
                # Override existing translation
                original = chapter_glossary[source_term]
                if original != override_translation:
                    print(f"    [dim]Override: '{source_term}': '{original}' → '{override_translation}'[/dim]")
            else:
                # Add new term not in KB
                print(f"    [dim]Added from config: '{source_term}' → '{override_translation}'[/dim]")
            chapter_glossary[source_term] = override_translation

    return chapter_glossary

# --- Pass 1: Build the Initial, Potentially Conflicting Map ---

def _build_local_entity_map(scout_report: dict, kb: dict, lore_map: dict, project_config: ProjectConfig) -> dict:
    """
    Builds the preliminary local entity map. This pass focuses on gathering
    and formatting data, without worrying about duplicate references yet.
    Applies attribute overrides from config.
    """
    local_entity_map: Dict[str, Dict[str, Any]] = {}

    # 1. Find which entities are actually active in this chapter's insights.
    active_local_ids: Set[str] = set()
    for insight in scout_report.get("paragraph_insights", []):
        for role in ["speaker", "subject", "pov"]:
            if local_id := insight.get(f"{role}_entity_id"):
                active_local_ids.add(local_id)

    # 2. For each active entity, create its context object.
    for local_id in active_local_ids:
        map_entry = lore_map.get(local_id)
        if not map_entry:
            continue

        local_entity_context = {}

        # Handle transient entities defined directly in the lore map
        if map_entry.get("type") == "entity":
            entity_data = map_entry.get("value", {})
            local_entity_context = {
                "canonical_ref": entity_data.get("canonical_ref", "(unknown)") or "(unknown)",
                "gender": entity_data.get("attributes", {}).get("gender")
            }

        # Handle permanent entities that reference the main KB
        elif map_entry.get("type") == "ref":
            global_id = map_entry.get("value")
            entity = kb.get("entities", {}).get(global_id)
            if not entity:
                continue

            # Use the canonical_ref directly from the KB entity
            local_entity_context = {
                "canonical_ref": entity.get("canonical_ref", "(unknown)"),
                "gender": entity.get("attributes", {}).get("gender")
            }

        # Apply attribute overrides from config
        if local_entity_context:
            canonical_ref = local_entity_context.get("canonical_ref")

            if canonical_ref in project_config.attribute_overrides:
                overrides = project_config.attribute_overrides[canonical_ref]

                for attr_name, override_value in overrides.items():
                    original = local_entity_context.get(attr_name)
                    if original != override_value:
                        print(f"    [dim]Override: {canonical_ref}.{attr_name}: '{original}' → '{override_value}'[/dim]")
                        local_entity_context[attr_name] = override_value

            local_entity_map[local_id] = local_entity_context

    return local_entity_map


# --- Pass 2: Resolve Conflicts in the Map ---

def _resolve_ref_conflicts(local_entity_map: dict) -> dict:
    """
    Takes the preliminary entity map and resolves duplicate canonical_refs
    by appending a unique index (e.g., 'Gyeoul ::1', 'Gyeoul ::2').
    This handles the "time-travel" scenario.
    """
    # Group local IDs by their generated canonical reference string
    refs_to_ids: Dict[str, List[str]] = defaultdict(list)
    for local_id, data in local_entity_map.items():
        if ref := data.get("canonical_ref"):
            refs_to_ids[ref].append(local_id)

    # Iterate through the groups and modify the map only where conflicts exist
    for ref, local_ids in refs_to_ids.items():
        if len(local_ids) > 1:
            # A conflict was found! More than one local_id has the same ref.
            print(f"  [dim]Conflict detected for ref '{ref}'. Assigning unique indices.[/dim]")
            for i, local_id in enumerate(local_ids, start=1):
                local_entity_map[local_id]["canonical_ref"] = f"{ref} ::{i}"

    return local_entity_map


# --- Main Orchestrator Function ---

def generate_context(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """
    Main function for the Context Generator. It synthesizes the scout report,
    lore map, and knowledge base into a structured, token-efficient JSON context file.
    """
    print(f"  🧠 Starting Context Generation for chapter {chapter_id}...")

    # --- 1. Load All Necessary Data Files ---
    try:
        kb_path = project_paths.get_kb_path(chapter_id)
        scout_report_path = project_paths.get_scout_report_path(chapter_id)
        lore_map_path = project_paths.get_lore_map_path(chapter_id)
        normalized_html_path = project_paths.get_normalized_html_path(chapter_id)

        kb = _load_json_file(kb_path)
        lang_helper = get_language_helper(project_config.source_language)
        scout_report = load_and_sanitize_scout_report(
            scout_report_path,
            lang_helper,
            verbose=False  # Don't need verbose output here
        )
        lore_map = _load_json_file(lore_map_path)

        with open(normalized_html_path, 'r', encoding='utf-8') as f:
            chapter_text = f.read()

    except FileNotFoundError as e:
        print(f"[bold red]Error:[/] Could not generate context. Missing dependency file: {e}")
        raise

    # --- 2. Build Chapter-Specific Glossary ---
    chapter_glossary = _build_chapter_glossary(kb, chapter_text, project_config)

    # --- 3. Build and Resolve the Local Entity Map (Two-Pass Approach) ---
    preliminary_entity_map = _build_local_entity_map(scout_report, kb, lore_map, project_config)
    final_entity_map = _resolve_ref_conflicts(preliminary_entity_map)

    # --- 4. Assemble Paragraph Hints (Simple ID Mapping) ---
    paragraph_hints: Dict[str, Dict[str, Optional[str]]] = {}
    for insight in scout_report.get("paragraph_insights", []):
        p_id = insight.get("p_id")
        if not p_id:
            continue

        hints_for_p = {
            "speaker": insight.get("speaker_entity_id"),
            "subject": insight.get("subject_entity_id"),
            "pov": insight.get("pov_entity_id"),
        }

        if any(hints_for_p.values()):
            paragraph_hints[p_id] = hints_for_p

    # --- 5. Final Assembly and Save ---
    final_context = {
        "glossary": chapter_glossary,
        "entities": final_entity_map,
        "paragraph_hints": paragraph_hints
    }

    output_context_path = project_paths.get_context_path(chapter_id)
    with open(output_context_path, 'w', encoding='utf-8') as f:
        json.dump(final_context, f, indent=2, ensure_ascii=False)

    print(f"  ✅ Token-efficient context file saved to [green]{output_context_path.name}[/green]")
