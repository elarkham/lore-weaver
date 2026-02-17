# src/loreweaver/loremaster.py
"""
LoreMaster: Knowledge Base Management System

This module handles the consolidation of scout reports into a persistent
knowledge base that tracks entities, their relationships, and attributes
across chapters.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

from rich import print

from loreweaver.scout_sanitizer import ScoutReportSanitizer, load_and_sanitize_scout_report

from .paths import ProjectPaths
from .config import ProjectConfig

from .models import (
    KBEntity,
    KBIdentifier,
    KnowledgeBase,
)

from .language_helpers import get_language_helper, LanguageHelper


# ============================================================================
# CONSTANTS AND CONFIGURATION
# ============================================================================

# Identifier weight configuration for matching and merging
IDENTIFIER_WEIGHTS = {
    'PROPER_NAME': 1.0,
    'ALIAS': 0.9,
    'FAMILY_NAME': 0.8,
    'ROLE': 0.3,
}


# Matching thresholds - TUNE THESE TO PREVENT FALSE MERGES
MIN_MATCH_SCORE = 0.7

# Cleanup thresholds
STALE_IDENTIFIER_THRESHOLD = 30  # chapters
MIN_IDENTIFIER_WEIGHT = 0.1

# ============================================================================
# KNOWLEDGE BASE ENTITY CONSOLIDATION
# ============================================================================

def _consolidate_scout_report_into_entities(
    scout_report: dict, kb: KnowledgeBase, chapter_id: int, lang_helper, existing_family_names: set
) -> Tuple[List[KBEntity], Dict[str, KBEntity]]:
    """
    Pass 2: Consolidates the scout report into a single list of KBEntity objects.
    Family name conversions have already been applied upstream.
    """
    print("    - Consolidating scout report into temporary entities...")
    consolidated_entities: List[KBEntity] = []
    local_to_entity_map: Dict[str, KBEntity] = {}

    if existing_family_names:
        print(f"      [dim]Found {len(existing_family_names)} existing family names in KB: {list(existing_family_names)[:5]}...[/dim]")

    # Priority order (PERSON_WITH_TITLE already converted to PROPER_NAME)
    name_priority_order = ['PROPER_NAME', 'ALIAS', 'FAMILY_NAME', 'ROLE']

    # Group observations by local_id
    local_id_groups = {}
    for local_entity_data in scout_report.get('local_entities', []):
        local_id = local_entity_data['local_id']
        local_id_groups[local_id] = local_entity_data

    # Collect attributes by local_id
    attributes_by_local_id = defaultdict(dict)
    for attr_obs in scout_report.get('attribute_observations', []):
        local_id = attr_obs.get('local_id')
        attr_name = attr_obs.get('name')
        attr_value = attr_obs.get('value')

        if local_id and attr_name and attr_value:
            if attr_name == 'gender' and 'gender' not in attributes_by_local_id[local_id]:
                attributes_by_local_id[local_id]['gender'] = attr_value
                print(f"      [green]Found gender attribute for {local_id}: {attr_value}[/green]")
            elif attr_name != 'gender':
                attributes_by_local_id[local_id][attr_name] = attr_value

    # Process each local entity
    for local_id, local_entity_data in local_id_groups.items():
        entity_type = local_entity_data.get('entity_type', 'unknown')

        if entity_type not in ['character', 'creature', 'organization', 'location', 'item', 'concept']:
            print(f"      [yellow]Unusual entity type for {local_id}: '{entity_type}'[/yellow]")
            entity_type = 'character'

        evidence = [
            obs for obs in scout_report.get("identity_observations", [])
            if obs.get('local_id') == local_id
        ]

        # Filter out low-frequency names
        name_counts = defaultdict(int)
        name_to_obs = defaultdict(list)

        for obs in evidence:
            mention_type = obs.get('mention_type', '')
            name = obs.get('name', '')

            if name and mention_type in ['PROPER_NAME', 'ALIAS', 'ROLE', 'FAMILY_NAME']:
                name_counts[name] += 1
                name_to_obs[name].append(obs)

        if name_counts:
            max_count = max(name_counts.values())
            if max_count > 1:
                min_threshold = max(2, max_count * 0.3)
                filtered_evidence = []
                for name, count in name_counts.items():
                    if count >= min_threshold:
                        filtered_evidence.extend(name_to_obs[name])
                    else:
                        print(f"      [yellow]Filtering out low-frequency name '{name}' for {local_id} ({count} vs {max_count} observations)[/yellow]")
                evidence = filtered_evidence

        # Collect unique identifiers with initial weights
        seen_normalized = {}
        unique_identifiers = []

        for obs in evidence:
            if not obs.get('name'):
                continue

            mention_type = obs['mention_type']

            if mention_type not in ['PROPER_NAME', 'ALIAS', 'ROLE', 'FAMILY_NAME']:
                continue

            name = obs['name']
            normalized = lang_helper.normalize_name(name)

            # Check if we've seen a subset/superset of this name
            should_add = True
            for seen_norm, seen_id in seen_normalized.items():
                if lang_helper.is_name_subset(normalized, seen_norm):
                    if (mention_type in name_priority_order and
                        seen_id.type in name_priority_order):
                        if name_priority_order.index(mention_type) < name_priority_order.index(seen_id.type):
                            seen_id.type = mention_type
                    should_add = False
                    break

            if should_add:
                # Trust the mention_type from the scout report (already processed upstream)
                identifier = KBIdentifier(
                    value=name,
                    type=mention_type,
                    weight=IDENTIFIER_WEIGHTS.get(mention_type, 0.5),
                    last_seen_chapter=chapter_id
                )
                unique_identifiers.append(identifier)
                seen_normalized[normalized] = identifier

        # Determine the primary identifier type
        # Special case: if entity only has FAMILY_NAME identifiers, use FAMILY_NAME as primary
        identifier_types = set(id.type for id in unique_identifiers)

        if identifier_types == {'FAMILY_NAME'}:
            primary_type = 'FAMILY_NAME'
        else:
            # Use priority order
            primary_type = 'ROLE'
            for id_type in name_priority_order:
                if any(id.type == id_type for id in unique_identifiers):
                    primary_type = id_type
                    break

            if primary_type == 'ROLE' and not any(id.type == 'ROLE' for id in unique_identifiers):
                if unique_identifiers:
                    primary_type = unique_identifiers[0].type

        # Build complete attributes dictionary
        entity_attributes = {}
        if 'attributes' in local_entity_data and local_entity_data['attributes']:
            entity_attributes.update(local_entity_data['attributes'])

        if local_id in attributes_by_local_id:
            for attr_name, attr_value in attributes_by_local_id[local_id].items():
                if attr_name == 'gender' and entity_type not in ['character', 'creature']:
                    continue
                entity_attributes[attr_name] = attr_value

        new_entity = KBEntity(
            primary_identifier_type=primary_type,
            type=entity_type,
            identifiers=unique_identifiers,
            first_seen_chapter=chapter_id,
            last_seen_chapter=chapter_id,
            attributes=entity_attributes
        )
        new_entity = inject_canonical_ref(kb, new_entity)
        consolidated_entities.append(new_entity)
        local_to_entity_map[local_id] = new_entity

    # Summary statistics
    gender_count = sum(1 for e in consolidated_entities
                      if e.type in ['character', 'creature'] and 'gender' in e.attributes)
    total_characters = sum(1 for e in consolidated_entities
                          if e.type in ['character', 'creature'])
    if total_characters > 0:
        print(f"      [cyan]Gender summary: {gender_count}/{total_characters} character entities have gender[/cyan]")

    return consolidated_entities, local_to_entity_map

# ============================================================================
# ENTITY TRIAGING AND CLASSIFICATION
# ============================================================================

def _triage_entities(
    all_entities: List[KBEntity]
) -> Tuple[List[KBEntity], List[KBEntity]]:
    """
    Pass 3: Triages entities into global vs generic categories.
    """
    print("    - Triaging entities into global vs generic...")
    global_entities = []
    generic_entities = []

    for entity in all_entities:
        # An entity is "generic" if it only has ROLE identifiers
        has_non_role = any(id.type != 'ROLE' for id in entity.identifiers)

        if has_non_role:
            global_entities.append(entity)
        else:
            generic_entities.append(entity)

    print(f"      Global entities: {len(global_entities)}, Generic entities: {len(generic_entities)}")
    return global_entities, generic_entities


# ============================================================================
# MATCHING AND SCORING FUNCTIONS
# ============================================================================
def _calculate_match_score(
    new_entity: KBEntity,
    kb_entity: KBEntity,
    lang_helper,
    allow_cross_type: bool = False
) -> float:
    """
    Calculates a weighted match score between two entities.
    Returns a score from 0.0 (no match) to higher values (strong match).

    Args:
        allow_cross_type: If True, allows matching between character and creature types
    """
    # Check if new entity ONLY has FAMILY_NAME identifiers
    new_is_family_only = (
        len(new_entity.identifiers) > 0 and
        all(id.type == 'FAMILY_NAME' for id in new_entity.identifiers)
    )

    # SPECIAL CASE: Family-only entity matching
    if new_is_family_only:
        new_families = {id.value for id in new_entity.identifiers if id.type == 'FAMILY_NAME'}
        kb_families = {id.value for id in kb_entity.identifiers if id.type == 'FAMILY_NAME'}

        if new_families & kb_families:  # They share at least one family name
            # Check type compatibility
            if not allow_cross_type and new_entity.type != kb_entity.type:
                return 0.0

            # For cross-type matching, only allow character <-> creature
            if allow_cross_type:
                valid_types = {'character', 'creature'}
                if new_entity.type not in valid_types or kb_entity.type not in valid_types:
                    return 0.0

            # Match to the entity with this family name
            print(f"        [green]Family-only match: {new_families & kb_families}[/green]")
            return 0.8  # Exceeds MIN_MATCH_SCORE, ensures match
        else:
            return 0.0  # No family name match

    # REGULAR MATCHING for entities with non-family identifiers

    # Early family name check - prevent merging different families
    new_families = {id.value for id in new_entity.identifiers if id.type == 'FAMILY_NAME'}
    kb_families = {id.value for id in kb_entity.identifiers if id.type == 'FAMILY_NAME'}

    if new_families and kb_families and not (new_families & kb_families):
        return 0.0  # Different families, don't merge

    # Check type compatibility
    if not allow_cross_type and new_entity.type != kb_entity.type:
        return 0.0

    # For cross-type matching, only allow character <-> creature
    if allow_cross_type:
        valid_types = {'character', 'creature'}
        if new_entity.type not in valid_types or kb_entity.type not in valid_types:
            return 0.0

    total_score = 0.0
    has_non_family_match = False

    # Get org suffixes for special handling
    org_suffixes = lang_helper.get_organization_suffixes()

    # Group identifiers by type for both entities
    new_by_type = defaultdict(list)
    for id in new_entity.identifiers:
        new_by_type[id.type].append(id)

    kb_by_type = defaultdict(list)
    for id in kb_entity.identifiers:
        kb_by_type[id.type].append(id)

    # Check if new entity has PROPER_NAME that matches KB's FAMILY_NAME
    # This handles cases where someone is referred to by family name only
    new_proper_names = new_by_type.get('PROPER_NAME', [])
    kb_family_names = kb_by_type.get('FAMILY_NAME', [])

    for new_proper in new_proper_names:
        for kb_family in kb_family_names:
            if new_proper.value == kb_family.value:
                # This is actually a family name reference!
                print(f"        [dim]PROPER_NAME '{new_proper.value}' matches FAMILY_NAME in KB[/dim]")
                # Give it a moderate score - enough to match but not too high
                total_score += 0.7 * kb_family.weight
                has_non_family_match = True  # Treat this as a match

    # Check non-FAMILY_NAME types for matches
    for id_type in ['PROPER_NAME', 'ALIAS', 'ROLE']:
        type_weight = IDENTIFIER_WEIGHTS.get(id_type, 0.5)
        new_ids = new_by_type.get(id_type, [])
        kb_ids = kb_by_type.get(id_type, [])

        if not new_ids or not kb_ids:
            continue

        # Check for matches with this type
        for new_id in new_ids:
            for kb_id in kb_ids:
                # Special handling for organization entities
                if new_entity.type == 'organization' and kb_entity.type == 'organization':
                    # Don't match if either identifier is just a bare org suffix
                    if new_id.value in org_suffixes or kb_id.value in org_suffixes:
                        continue
                    # Don't match if normalized versions are just org suffixes
                    new_norm = lang_helper.normalize_name(new_id.value)
                    kb_norm = lang_helper.normalize_name(kb_id.value)
                    if new_norm in [lang_helper.normalize_name(s) for s in org_suffixes]:
                        continue
                    if kb_norm in [lang_helper.normalize_name(s) for s in org_suffixes]:
                        continue

                match_found = False
                if id_type == 'PROPER_NAME':
                    # Use language-specific name matching
                    if lang_helper.is_name_subset(new_id.value, kb_id.value):
                        total_score += type_weight * kb_id.weight
                        match_found = True
                else:
                    # Exact match for other types
                    if new_id.value == kb_id.value:
                        total_score += type_weight * kb_id.weight
                        match_found = True

                if match_found:
                    has_non_family_match = True

    # Handle FAMILY_NAME scoring for regular entities (not family-only)
    family_weight = IDENTIFIER_WEIGHTS.get('FAMILY_NAME', 0.4)
    new_family_ids = new_by_type.get('FAMILY_NAME', [])
    kb_family_ids = kb_by_type.get('FAMILY_NAME', [])

    if new_family_ids and kb_family_ids:
        for new_id in new_family_ids:
            for kb_id in kb_family_ids:
                if new_id.value == kb_id.value:
                    if has_non_family_match:
                        # Family name as supporting evidence when we have other matches
                        total_score += family_weight * kb_id.weight
                    # else: Family name alone isn't enough when entity has other identifiers
                    # (but we already handled family-only entities above)

    return total_score

def _find_match_for_entity_weighted(
    entity: KBEntity,
    kb: KnowledgeBase,
    lang_helper,
    allow_cross_type: bool = False
) -> Optional[Tuple[str, Set[str], bool]]:
    """
    Finds the best matching entity in the KB using weighted scoring.
    For family-only matches, prefers the oldest entity.
    """
    best_match_id = None
    best_score = 0.0
    best_matched_identifiers = set()
    is_cross_type_match = False
    best_first_seen = float('inf')  # Track first seen chapter for tie-breaking

    for global_id, kb_entity in kb.entities.items():
        score = _calculate_match_score(entity, kb_entity, lang_helper, allow_cross_type)

        if score >= MIN_MATCH_SCORE:
            # For equal scores, prefer older entities (lower first_seen_chapter)
            if (score > best_score or
                (score == best_score and kb_entity.first_seen_chapter < best_first_seen)):
                best_score = score
                best_match_id = global_id
                best_first_seen = kb_entity.first_seen_chapter

                # Track which identifiers matched
                best_matched_identifiers = set()
                for new_id in entity.identifiers:
                    for kb_id in kb_entity.identifiers:
                        if new_id.type == 'PROPER_NAME' and kb_id.type == 'PROPER_NAME':
                            if lang_helper.is_name_subset(new_id.value, kb_id.value):
                                best_matched_identifiers.add(kb_id.value)
                        elif new_id.value == kb_id.value:
                            best_matched_identifiers.add(kb_id.value)

                # Track if this was a cross-type match
                is_cross_type_match = (allow_cross_type and entity.type != kb_entity.type)

    if best_match_id:
        return (best_match_id, best_matched_identifiers, is_cross_type_match)
    return None


# ============================================================================
# ENTITY MERGING AND WEIGHT UPDATES
# ============================================================================

def _update_identifier_weights(
    target: KBEntity,
    source: KBEntity,
    chapter_id: int,
    matched_identifiers: Set[str],
    lang_helper: LanguageHelper  # Add this parameter
):
    """
    Updates identifier weights based on what matched during merging.
    Consolidates identifiers with the same normalized form.
    """
    # Weight adjustment parameters
    MATCH_BOOST = 0.1  # Boost for identifiers that matched
    DECAY_FACTOR = 0.95  # Decay for identifiers that didn't match
    MAX_WEIGHT = 2.0  # Maximum weight cap

    # Build a map of normalized -> best identifier for deduplication
    normalized_map = {}

    # Process existing target identifiers
    for identifier in target.identifiers:
        normalized = lang_helper.normalize_name(identifier.value)

        if normalized in normalized_map:
            # Keep the one with higher weight or better type
            existing = normalized_map[normalized]
            if identifier.weight > existing.weight:
                normalized_map[normalized] = identifier
            elif identifier.weight == existing.weight:
                # Prefer PROPER_NAME > ALIAS > ROLE
                type_priority = {'PROPER_NAME': 3, 'ALIAS': 2, 'ROLE': 1}
                if type_priority.get(identifier.type, 0) > type_priority.get(existing.type, 0):
                    normalized_map[normalized] = identifier
        else:
            normalized_map[normalized] = identifier

        # Apply weight updates
        if identifier.value in matched_identifiers:
            identifier.weight = min(identifier.weight + MATCH_BOOST, MAX_WEIGHT)
            identifier.last_seen_chapter = chapter_id
        else:
            identifier.weight *= DECAY_FACTOR

    # Add new identifiers from source
    for source_id in source.identifiers:
        normalized = lang_helper.normalize_name(source_id.value)

        if normalized in normalized_map:
            # Update existing identifier with same normalized form
            existing = normalized_map[normalized]
            existing.weight = min(existing.weight + source_id.weight * 0.1, MAX_WEIGHT)
            existing.last_seen_chapter = max(existing.last_seen_chapter, chapter_id)
        else:
            # Add new identifier
            new_identifier = KBIdentifier(
                value=source_id.value,
                type=source_id.type,
                weight=IDENTIFIER_WEIGHTS.get(source_id.type, 0.5),
                last_seen_chapter=chapter_id
            )
            normalized_map[normalized] = new_identifier

    # Replace target identifiers with deduplicated list
    target.identifiers = list(normalized_map.values())

def _merge_entities_weighted(
    target: KBEntity,
    source: KBEntity,
    chapter_id: int,
    matched_identifiers: set,
    lang_helper: LanguageHelper,
    kb: KnowledgeBase,
    is_cross_type: bool = False
):
    """
    Merges entities with weight updates based on what matched.
    Handles cross-type merging for character/creature entities.
    CRITICAL: Properly handles gender attribute merging.
    """
    # Debug: Log what we're merging
    target_name = target.canonical_ref or (target.identifiers[0].value if target.identifiers else "Unknown")
    source_name = source.canonical_ref or (source.identifiers[0].value if source.identifiers else "Unknown")
    print(f"      [dim]Merging '{source_name}' into '{target_name}'[/dim]")

    # Log gender status before merge
    if target.type in ['character', 'creature'] or source.type in ['character', 'creature']:
        target_gender = target.attributes.get('gender', 'MISSING')
        source_gender = source.attributes.get('gender', 'MISSING')
        print(f"        [cyan]Pre-merge gender - Target: {target_gender}, Source: {source_gender}[/cyan]")

    # Handle type change for character/creature cross-type merges
    if is_cross_type and target.type in ['character', 'creature'] and source.type in ['character', 'creature']:
        print(f"        [yellow]Cross-type merge: updating {target.type} -> {source.type}[/yellow]")
        target.type = source.type

    # Update weights based on matches
    _update_identifier_weights(target, source, chapter_id, matched_identifiers, lang_helper)


    # CRITICAL: Merge attributes with proper gender handling
    for key, value in source.attributes.items():
        if key == 'gender':
            # Gender merging rules:
            # 1. If target has no gender, always take source gender
            # 2. If target has gender and source has different gender, keep target (log warning)
            # 3. If both have same gender, no action needed

            # Check if this entity type should have gender
            valid_types = ['character', 'creature']
            if target.type not in valid_types and source.type not in valid_types:
                print(f"        [dim]Skipping gender for non-character entity type: {target.type}[/dim]")
                continue

            if 'gender' not in target.attributes:
                # Target has no gender, take source
                target.attributes['gender'] = value
                print(f"        [green]✓ Added gender to target: {value}[/green]")
            elif target.attributes['gender'] != value:
                # Conflict - keep target
                print(f"        [yellow]⚠ Gender conflict: keeping target '{target.attributes['gender']}' over source '{value}'[/yellow]")
            # else: same gender, no action needed
        else:
            # For non-gender attributes, add if missing
            if key not in target.attributes:
                target.attributes[key] = value

    # Post-merge validation
    if target.type in ['character', 'creature']:
        if 'gender' in target.attributes:
            print(f"        [green]✓ Post-merge: {target.type} has gender: {target.attributes['gender']}[/green]")

    # Update last seen
    target.last_seen_chapter = chapter_id

    # Refresh canonical_ref to use best available identifier
    inject_canonical_ref(kb, target)


# ============================================================================
# GLOBAL ENTITY RESOLUTION
# ============================================================================

def _resolve_and_update_globals(
    kb: KnowledgeBase,
    global_entities: List[KBEntity],
    local_to_entity_map: Dict[str, KBEntity],
    lang_helper,
    chapter_id: int
) -> Dict[str, str]:
    """
    Pass 4: Resolves and updates global entities using weighted matching.
    Includes cross-type matching for character/creature entities.
    """
    print("    - Resolving global entities with weighted matching...")
    resolved_map: Dict[str, str] = {}

    # Track gender statistics
    new_with_gender = 0
    new_without_gender = 0
    merged_added_gender = 0
    merged_kept_gender = 0

    for entity in global_entities:
        # Find the original local_id for this entity
        local_id = next(
            (lid for lid, e in local_to_entity_map.items() if e is entity),
            None
        )
        if not local_id:
            continue

        # Track if this entity has gender
        entity_has_gender = 'gender' in entity.attributes
        entity_is_character = entity.type in ['character', 'creature']

        # Try same-type matching first
        match_result = _find_match_for_entity_weighted(entity, kb, lang_helper, allow_cross_type=False)

        # If no same-type match and entity is character/creature, try cross-type matching
        if not match_result and entity.type in ['character', 'creature']:
            print(f"      [dim]No same-type match for {entity.type}, trying cross-type matching...[/dim]")
            match_result = _find_match_for_entity_weighted(entity, kb, lang_helper, allow_cross_type=True)

        if match_result:
            matched_id, matched_identifiers, is_cross_type = match_result

            # Check if we're adding gender to an existing entity
            existing_entity = kb.entities[matched_id]
            had_gender_before = 'gender' in existing_entity.attributes

            _merge_entities_weighted(
                kb.entities[matched_id],
                entity,
                chapter_id,
                matched_identifiers,
                lang_helper,
                kb,
                is_cross_type
            )

            # Track gender statistics
            if entity_is_character and entity_has_gender:
                if not had_gender_before:
                    merged_added_gender += 1
                else:
                    merged_kept_gender += 1

            kb.entities[matched_id].last_seen_chapter = chapter_id
            resolved_map[local_id] = matched_id
        else:
            # Create new entity
            new_id = _get_next_global_id(kb)
            print(f"      - Creating new global entity {new_id} for '{local_id}'")

            # Track gender statistics for new entities
            if entity_is_character:
                if entity_has_gender:
                    new_with_gender += 1
                    print(f"        [green]✓ New {entity.type}::{entity.canonical_ref} with gender: {entity.attributes['gender']}[/green]")
                else:
                    new_without_gender += 1
                    print(f"        [red]⚠ New {entity.type}::{entity.canonical_ref} WITHOUT gender[/red]")

            # Set initial weights and last_seen for all identifiers
            for identifier in entity.identifiers:
                identifier.last_seen_chapter = chapter_id
                identifier.weight = IDENTIFIER_WEIGHTS.get(identifier.type, 0.5)

            kb.entities[new_id] = entity
            resolved_map[local_id] = new_id

    # Report statistics
    if new_with_gender + new_without_gender + merged_added_gender + merged_kept_gender > 0:
        print(f"      [cyan]Gender statistics for this chapter:[/cyan]")
        print(f"        New entities with gender: {new_with_gender}")
        print(f"        New entities without gender: {new_without_gender}")
        print(f"        Existing entities that gained gender: {merged_added_gender}")
        print(f"        Existing entities that kept gender: {merged_kept_gender}")

    # Link glossary entries to their source entities
    for global_id, entity in kb.entities.items():
        for identifier in entity.identifiers:
            if identifier.value in kb.glossary:
                kb.glossary[identifier.value]['source_entity_id'] = global_id

    return resolved_map

def _globally_update_family_names(kb: KnowledgeBase, scout_report: dict):
    """
    Bi-directional family name synchronization with evidence validation.
    Only promotes names to FAMILY_NAME if we have strong evidence.
    """
    print("    - Synchronizing family name classifications...")

    # Collect FAMILY_NAME values that have strong evidence (seen with given names)
    strong_family_names = set()
    weak_family_names = set()

    for obs in scout_report.get('identity_observations', []):
        if obs.get('mention_type') == 'FAMILY_NAME':
            name = obs.get('name')
            if obs.get('has_given_name', False):
                strong_family_names.add(name)
            else:
                weak_family_names.add(name)

    # Collect existing FAMILY_NAME values from KB (these are trusted)
    kb_family_names = set()
    for kb_entity in kb.entities.values():
        for identifier in kb_entity.identifiers:
            if identifier.type == 'FAMILY_NAME':
                kb_family_names.add(identifier.value)

    # Only use names with strong evidence for global updates
    # Strong evidence = seen with given name OR already in KB
    validated_family_names = strong_family_names | kb_family_names

    # Weak names that aren't validated get demoted
    demoted_names = weak_family_names - validated_family_names

    if demoted_names:
        print(f"      [yellow]Demoting weak family names: {list(demoted_names)}[/yellow]")
        # Demote weak FAMILY_NAMEs back to PROPER_NAME in scout report
        for obs in scout_report.get('identity_observations', []):
            if obs.get('mention_type') == 'FAMILY_NAME' and obs.get('name') in demoted_names:
                obs['mention_type'] = 'PROPER_NAME'
                obs.pop('has_given_name', None)  # Clean up the flag

    if not validated_family_names:
        return set()

    print(f"      [green]Validated family names: {len(validated_family_names)} - {list(validated_family_names)[:5]}...[/green]")

    # Update KB with validated family names only
    kb_conversions = 0
    for global_id, kb_entity in kb.entities.items():
        for identifier in kb_entity.identifiers:
            if identifier.type == 'PROPER_NAME' and identifier.value in validated_family_names:
                print(f"        [dim]KB: Converting '{identifier.value}' to FAMILY_NAME in {global_id}[/dim]")
                identifier.type = 'FAMILY_NAME'
                identifier.weight = min(identifier.weight, IDENTIFIER_WEIGHTS.get('FAMILY_NAME', 0.4))
                kb_conversions += 1

    # Update scout report with KB's family names (these are trusted)
    scout_conversions = 0
    for obs in scout_report.get('identity_observations', []):
        if obs.get('mention_type') == 'PROPER_NAME' and obs.get('name') in kb_family_names:
            print(f"        [dim]Scout: Converting '{obs['name']}' to FAMILY_NAME (from KB)[/dim]")
            obs['mention_type'] = 'FAMILY_NAME'
            scout_conversions += 1

    if kb_conversions > 0:
        print(f"      [green]✓ Converted {kb_conversions} KB identifiers to FAMILY_NAME[/green]")
    if scout_conversions > 0:
        print(f"      [green]✓ Converted {scout_conversions} scout observations to FAMILY_NAME[/green]")

    return validated_family_names


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def _get_next_global_id(kb: KnowledgeBase) -> str:
    """Generate the next available global entity ID."""
    if not kb.entities:
        return "g1"

    max_id = max(int(gid[1:]) for gid in kb.entities.keys() if gid.startswith('g'))
    return f"g{max_id + 1}"

def inject_canonical_ref(kb: KnowledgeBase, entity: KBEntity) -> KBEntity:
    """
    Injects the canonical_ref field into an entity based on its best available identifier.
    Priority: PROPER_NAME > ALIAS > FAMILY_NAME > ROLE
    Within each type, selects the identifier with the highest weight.
    Uses the translated version from glossary for better debugging.
    """
    canonical_value = None

    # Check identifiers in priority order
    priority_order = [
        ('PROPER_NAME', ''),
        ('ALIAS', ''),
        ('FAMILY_NAME', ''),
        ('ROLE', '({})')  # Wrap roles in parentheses
    ]

    for id_type, format_template in priority_order:
        # Get all matching identifiers of this type (keep full objects for weight access)
        matching_identifiers = [id for id in entity.identifiers if id.type == id_type]
        if matching_identifiers:
            # Sort by weight (descending) and take the highest weighted one
            best_identifier = max(matching_identifiers, key=lambda id: id.weight)
            canonical_value = best_identifier.value

            # Get translation from glossary if available
            if canonical_value in kb.glossary:
                translated = kb.glossary[canonical_value].get('translation', canonical_value)
            else:
                translated = canonical_value

            # Apply formatting if needed (for ROLE)
            if format_template:
                entity.canonical_ref = format_template.format(translated)
            else:
                entity.canonical_ref = translated
            break

    # Fallback if no identifiers at all (shouldn't happen)
    if not entity.canonical_ref and entity.identifiers:
        # Also use highest weight for fallback
        best_identifier = max(entity.identifiers, key=lambda id: id.weight)
        if best_identifier.value in kb.glossary:
            entity.canonical_ref = kb.glossary[best_identifier.value].get('translation', best_identifier.value)
        else:
            entity.canonical_ref = best_identifier.value

    return entity


#def _update_glossary(kb: KnowledgeBase, scout_report: dict):
#    """Updates the KB glossary with new terms from the scout report."""
#    # High-trust types that should be global
#    high_trust_types = {'PROPER_NAME', 'ALIAS'}
#
#    # Add identity observations to glossary
#    for obs in scout_report.get('identity_observations', []):
#        name = obs.get('name')
#        if name and name not in kb.glossary:
#            kb.glossary[name] = {
#                "translation": obs.get('translation', name.capitalize()),
#                "is_global": obs.get('mention_type') in high_trust_types
#            }
#
#    # Add glossary terms (these are always global)
#    for term_data in scout_report.get('glossary_terms', []):
#        term = term_data.get('term_value', '')
#        translation = term_data.get('translation', '')
#
#        if term and term not in kb.glossary:
#            kb.glossary[term] = {
#                "translation": translation,
#                "is_global": True
#            }

def _update_glossary(kb: KnowledgeBase, scout_report: dict):
    """Updates the KB glossary with new terms from the scout report."""
    high_trust_types = {'PROPER_NAME', 'ALIAS', 'FAMILY_NAME'}

    # Build canonical family translations from existing KB
    canonical_family_translations = {}
    for term, entry in kb.glossary.items():
        if entry.get('is_family_name') and entry['translation'] != term:
            canonical_family_translations[term] = entry['translation']

    # Process identity observations
    for obs in scout_report.get('identity_observations', []):
        name = obs.get('name')
        if not name:
            continue

        translation = obs.get('translation', name)
        family_component = obs.get('family_name')
        family_translation = obs.get('family_translation')  # ← NEW: Use the preserved family translation

        # Handle FAMILY_NAME observations
        if obs.get('mention_type') == 'FAMILY_NAME':
            # Use the translation we have (it should be the family translation)
            kb.glossary[name] = {
                "translation": translation,
                "is_global": True,
                "is_family_name": True
            }
            # Update canonical translations
            if translation != name:
                canonical_family_translations[name] = translation

        # Handle compounds with family components
        elif family_component and family_component != name:
            # Check for translation consistency
            final_translation = translation

            if family_component in canonical_family_translations:
                # We have a canonical translation for this family
                canonical = canonical_family_translations[family_component]

                # If our family_translation differs, fix the compound
                if family_translation and family_translation != canonical:
                    print(f"      [yellow]Correcting family: {family_translation} → {canonical}[/yellow]")
                    final_translation = translation.replace(family_translation, canonical)
                    print(f"        [green]Corrected: {translation} → {final_translation}[/green]")
            elif family_translation:
                # First time seeing this family, make it canonical
                canonical_family_translations[family_component] = family_translation

            # Add the compound
            kb.glossary[name] = {
                "translation": final_translation,
                "is_global": obs.get('mention_type') in high_trust_types,
                "family_component": family_component
            }

            # Ensure family name is in glossary with proper translation
            if family_component not in kb.glossary:
                kb.glossary[family_component] = {
                    "translation": canonical_family_translations.get(family_component, family_component),
                    "is_global": True,
                    "is_family_name": True
                }

        # Regular entries
        elif name not in kb.glossary:
            kb.glossary[name] = {
                "translation": translation,
                "is_global": obs.get('mention_type') in high_trust_types
            }

    # Add glossary terms
    for term_data in scout_report.get('glossary_terms', []):
        term = term_data.get('term_value', '')
        translation = term_data.get('translation', '')

        if term and term not in kb.glossary:
            kb.glossary[term] = {
                "translation": translation,
                "is_global": True
            }

def _cleanup_kb_identifiers(kb: KnowledgeBase, current_chapter: int):
    """
    Periodically cleans up stale or low-weight identifiers from the KB.
    Called every N chapters to prevent unlimited growth.
    """
    print("    - Cleaning up stale identifiers...")

    for entity in kb.entities.values():
        # Remove stale identifiers
        entity.identifiers = [
            id for id in entity.identifiers
            if (current_chapter - id.last_seen_chapter) < STALE_IDENTIFIER_THRESHOLD
            or id.weight >= MIN_IDENTIFIER_WEIGHT
        ]

        # Ensure at least one identifier remains
        if not entity.identifiers and entity.canonical_ref:
            # Restore canonical identifier if all were removed
            entity.identifiers.append(KBIdentifier(
                value=entity.canonical_ref,
                type=entity.primary_identifier_type,
                weight=0.5,
                last_seen_chapter=entity.last_seen_chapter
            ))

def _finalize_kb_metadata(kb: KnowledgeBase):
    """Updates KB metadata and finalizes glossary links."""
    print("    - Finalizing KB metadata...")

    # Update glossary source_entity_id links
    for global_id, entity in kb.entities.items():
        # Inject canonical ref if missing
        entity = inject_canonical_ref(kb, entity)

        # Link glossary entries to this entity
        for identifier in entity.identifiers:
            if identifier.value in kb.glossary:
                kb.glossary[identifier.value]['source_entity_id'] = global_id

    # Update statistics
    kb.metadata['entity_counts'] = {
        'total': len(kb.entities),
        'by_type': {}
    }

    for entity in kb.entities.values():
        entity_type = entity.type
        kb.metadata['entity_counts']['by_type'][entity_type] = \
            kb.metadata['entity_counts']['by_type'].get(entity_type, 0) + 1


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def build_knowledge_base(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """
    Builds the knowledge base and lore map for the current chapter.
    """
    print(f"  📚 Starting LoreMaster processing for chapter {chapter_id}...")

    # Get language-specific helper
    lang_helper = get_language_helper(project_config.source_language)

    # Phase 1: Initialization
    scout_report_path = project_paths.get_scout_report_path(chapter_id)
    scout_report = load_and_sanitize_scout_report(
        scout_report_path,
        lang_helper,
        verbose=True
    )

    # Load KB
    previous_kb_path = project_paths.get_kb_path(chapter_id - 1)
    kb = KnowledgeBase.model_validate_json(
        previous_kb_path.read_text(encoding='utf-8')
    ) if chapter_id > 0 and previous_kb_path.exists() else KnowledgeBase()

    # Phase 2: Run the Refactored Pipeline
    _update_glossary(kb, scout_report)

    all_known_family_names = _globally_update_family_names(kb, scout_report)
    #all_known_family_names = set()

    all_new_entities, local_to_entity_map = _consolidate_scout_report_into_entities(
        scout_report, kb, chapter_id, lang_helper, all_known_family_names
    )

    global_entities, generic_entities = _triage_entities(all_new_entities)

    resolved_global_map = _resolve_and_update_globals(
        kb, global_entities, local_to_entity_map, lang_helper, chapter_id
    )

    if chapter_id % 50 == 0:
        _cleanup_kb_identifiers(kb, chapter_id)

    # Phase 3: Build Final Artifacts
    lore_map: Dict[str, Dict] = {}
    for local_id, global_id in resolved_global_map.items():
        lore_map[local_id] = {"type": "ref", "value": global_id}

    for entity in generic_entities:
        local_id = next(
            (lid for lid, e in local_to_entity_map.items() if e is entity),
            None
        )
        if local_id:
            lore_map[local_id] = {
                "type": "entity",
                "value": {
                    "type": entity.type,
                    "canonical_ref": entity.canonical_ref,
                    "attributes": entity.attributes
                }
            }


    _finalize_kb_metadata(kb)

    # Phase 4: Save
    kb.metadata.setdefault("processed_chapters", []).append(chapter_id)
    output_kb_path = project_paths.get_kb_path(chapter_id)
    with open(output_kb_path, 'w', encoding='utf-8') as f:
        f.write(kb.model_dump_json(indent=2))

    output_lore_map_path = project_paths.get_lore_map_path(chapter_id)
    with open(output_lore_map_path, 'w', encoding='utf-8') as f:
        json.dump(lore_map, f, indent=2, ensure_ascii=False)

    print(f"  ✅ Knowledge Base saved to [green]{output_kb_path.name}[/green]")
    print(f"  ✅ Lore Map saved to [green]{output_lore_map_path.name}[/green]")
