# src/loreweaver/scout_sanitizer.py
"""
Scout Report Sanitizer Module

Cleans and normalizes scout reports when they're loaded for processing.
Keeps the raw reports untouched on disk but provides clean data to consumers.
"""

from typing import Dict, Any, Set, Optional, List
from rich import print
from .language_helpers import LanguageHelper


class ScoutReportSanitizer:
    """Handles all scout report cleaning and normalization."""

    def __init__(self, lang_helper: LanguageHelper):
        """
        Initialize the sanitizer with a language helper.

        Args:
            lang_helper: Language-specific helper for text processing
        """
        self.lang_helper = lang_helper
        self.invalid_words = lang_helper.get_invalid_identifiers()
        self.generic_titles = lang_helper.get_generic_titles()
        self.org_suffixes = lang_helper.get_organization_suffixes()
        self.location_indicators = lang_helper.get_location_indicators()

    def sanitize(self, scout_report: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
        """
        Main sanitization entry point. Returns a cleaned copy of the scout report.
        """
        # Work on a deep copy to preserve the original
        import copy
        report = copy.deepcopy(scout_report)

        # Run sanitization passes in order
        self._normalize_field_names(report)  # Convert strings to dicts
        self._normalize_mention_types(report)
        self._normalize_all_names(report, verbose)
        self._filter_low_confidence(report)
        self._deduplicate_observations(report)
        self._filter_invalid_identifiers(report, verbose)
        self._fix_misclassified_entities(report, verbose)
        self._reclassify_locations(report, verbose)
        self._extract_family_name_mentions(report, verbose)  # Work with dicts
        self._extract_honorific_roles(report, verbose)  # ← ADD
        self._extract_title_roles(report, verbose)     # ← ADD
        self._harmonize_family_names(report, verbose)
        self._flatten_translations(report)  # Final step: flatten dicts to strings

        return report

    def _extract_title_roles(self, report: Dict[str, Any], verbose: bool):
        """
        Create ROLE observations from titles (Captain, Director, 部長, etc.)
        These indicate professional/social positions valuable for disambiguation.
        """
        if verbose:
            print("      [dim]Extracting roles from titles...[/dim]")

        titles_created = 0
        new_observations = []

        for obs in report.get('identity_observations', []):
            # Keep the original observation
            new_observations.append(obs)

            # If it has a title, create a ROLE observation
            title = obs.get('title')
            if title and obs.get('mention_type') == 'PROPER_NAME':
                role_obs = {
                    'p_id': obs['p_id'],
                    'local_id': obs['local_id'],
                    'confidence': obs.get('confidence', 1.0),
                    'mention_type': 'ROLE',
                    'value': title,
                    'name': title,
                }

                # Copy the title translation if available
                if 'translation' in obs and isinstance(obs['translation'], dict):
                    title_trans = obs['translation'].get('title')
                    if title_trans:
                        role_obs['translation'] = {"name": title_trans}

                new_observations.append(role_obs)
                titles_created += 1

                if verbose and titles_created <= 3:
                    print(f"        [dim]Created ROLE for title: {title} (entity: {obs.get('local_id')})[/dim]")

        report['identity_observations'] = new_observations

        if verbose and titles_created > 0:
            print(f"        [dim]Created {titles_created} ROLE observations from titles[/dim]")

        self._deduplicate_observations(report)

    def _extract_honorific_roles(self, report: Dict[str, Any], verbose: bool):
        """
        Create ROLE observations from honorifics.
        Honorifics often indicate relationships (oppa, unnie, senpai) that are valuable for disambiguation.
        """
        if verbose:
            print("      [dim]Extracting roles from honorifics...[/dim]")

        # Collect honorifics from PROPER_NAME observations
        honorific_roles_created = 0
        new_observations = []

        for obs in report.get('identity_observations', []):
            # Keep the original observation
            new_observations.append(obs)

            # If it has an honorific, create a ROLE observation too
            honorific = obs.get('honorific')
            if honorific and obs.get('mention_type') == 'PROPER_NAME':
                # Create a ROLE observation for the honorific
                role_obs = {
                    'p_id': obs['p_id'],
                    'local_id': obs['local_id'],
                    'confidence': obs.get('confidence', 1.0),
                    'mention_type': 'ROLE',
                    'value': honorific,  # Keep the raw honorific
                    'name': honorific,   # Use honorific as the name
                    # No translation needed - these are cultural terms
                }
                new_observations.append(role_obs)
                honorific_roles_created += 1

                if verbose and honorific_roles_created <= 3:
                    print(f"        [dim]Created ROLE for honorific: {honorific} (entity: {obs.get('local_id')})[/dim]")

        # Update the observations
        report['identity_observations'] = new_observations

        if verbose and honorific_roles_created > 0:
            print(f"        [dim]Created {honorific_roles_created} ROLE observations from honorifics[/dim]")

        # Deduplicate since we might create duplicate ROLE observations
        self._deduplicate_observations(report)

    def _harmonize_family_names(self, report: Dict[str, Any], verbose: bool):
        """
        Final harmonization: if any PROPER_NAME matches a known family name in this report,
        convert it to FAMILY_NAME for consistency.
        """
        if verbose:
            print("      [dim]Harmonizing family name mentions...[/dim]")

        # Step 1: Collect all family names from the report
        family_names = set()
        for obs in report.get('identity_observations', []):
            # Collect from FAMILY_NAME mentions
            if obs.get('mention_type') == 'FAMILY_NAME':
                if obs.get('name'):
                    family_names.add(obs['name'])
            # Also collect from PROPER_NAME mentions that have family_name field
            elif obs.get('mention_type') == 'PROPER_NAME' and obs.get('family_name'):
                family_names.add(obs['family_name'])

        if not family_names:
            return  # Nothing to harmonize

        # Step 2: Find and convert matching PROPER_NAMEs
        conversions = 0
        for obs in report.get('identity_observations', []):
            if obs.get('mention_type') != 'PROPER_NAME':
                continue

            # Check if this PROPER_NAME's name matches a known family name
            name = obs.get('name')
            if name in family_names:
                # This is actually a family name reference, convert it
                obs['mention_type'] = 'FAMILY_NAME'

                # Clean up fields that don't apply to FAMILY_NAME
                obs.pop('given_name', None)
                obs.pop('family_name', None)  # Remove redundant field

                conversions += 1
                if verbose and conversions <= 3:  # Show first few
                    print(f"        [dim]Converting PROPER_NAME '{name}' to FAMILY_NAME[/dim]")

        if verbose and conversions > 0:
            print(f"        [dim]Harmonized {conversions} PROPER_NAME → FAMILY_NAME conversions[/dim]")

    def _normalize_field_names(self, report: Dict[str, Any]):
        """Normalize field names for backwards compatibility."""
        # Handle identity_observations
        for obs in report.get('identity_observations', []):
            # Rename suggested_translation to translation
            if 'suggested_translation' in obs:
                old_value = obs.pop('suggested_translation')
                # If it's a string (old format), convert to dict
                if isinstance(old_value, str):
                    obs['translation'] = {"name": old_value}
                else:
                    # Already a dict, just rename the field
                    obs['translation'] = old_value

        # Handle glossary_terms
        for term in report.get('glossary_terms', []):
            if 'suggested_translation' in term:
                old_value = term.pop('suggested_translation')
                # If it's a string (old format), convert to dict
                if isinstance(old_value, str):
                    term['translation'] = {"name": old_value}
                else:
                    term['translation'] = old_value

        # Handle paragraph_insights - expand shortened field names
        for insight in report.get('paragraph_insights', []):
            if 'subj' in insight:
                insight['subject_entity_id'] = insight.pop('subj')
            if 'pov' in insight:
                insight['pov_entity_id'] = insight.pop('pov')
            if 'spkr' in insight:
                insight['speaker_entity_id'] = insight.pop('spkr')

    def _extract_family_name_mentions(self, report: Dict[str, Any], verbose: bool):
        """
        Extract FAMILY_NAME mentions from PROPER_NAME observations.
        Handles characters differently from organizations/locations.
        """
        if verbose:
            print("      [dim]Extracting family name mentions...[/dim]")

        # Build entity type lookup
        entity_types = {}
        for entity in report.get('local_entities', []):
            entity_types[entity['local_id']] = entity.get('entity_type', 'unknown')

        new_observations = []
        family_names_created = 0
        proper_names_split = 0

        for obs in report.get('identity_observations', []):
            # Only process PROPER_NAME mentions
            if obs.get('mention_type') != 'PROPER_NAME':
                new_observations.append(obs)
                continue

            family_name = obs.get('family_name')
            given_name = obs.get('given_name')
            local_id = obs.get('local_id')
            entity_type = entity_types.get(local_id, 'unknown')

            # Case 1: Both family and given name (character with full name) - split
            if family_name and given_name:
                # Create PROPER_NAME for given name
                given_obs = {
                    'p_id': obs['p_id'],
                    'local_id': obs['local_id'],
                    'confidence': obs.get('confidence', 1.0),
                    'mention_type': 'PROPER_NAME',
                    'value': obs.get('value'),
                    'name': given_name,
                }

                # Set translation for given name
                if 'translation' in obs and isinstance(obs['translation'], dict):
                    given_trans = obs['translation'].get('given_name')
                    if given_trans:
                        given_obs['translation'] = {"name": given_trans}

                new_observations.append(given_obs)

                # Create FAMILY_NAME observation
                family_obs = {
                    'p_id': obs['p_id'],
                    'local_id': obs['local_id'],
                    'confidence': obs.get('confidence', 1.0),
                    'mention_type': 'FAMILY_NAME',
                    'value': obs.get('value'),
                    'name': family_name,
                    'has_given_name': True,
                }

                if 'translation' in obs and isinstance(obs['translation'], dict):
                    family_trans = obs['translation'].get('family_name')
                    if family_trans:
                        family_obs['translation'] = {"name": family_trans}

                new_observations.append(family_obs)
                family_names_created += 1
                proper_names_split += 1

            # Case 2: Only family name - depends on entity type
            elif family_name and not given_name:
                if entity_type in ['organization', 'location']:
                    # For orgs/locations, KEEP the compound AND extract family name
                    # Keep original compound observation
                    new_observations.append(obs)  # This preserves family_name field

                    # Also create FAMILY_NAME observation
                    family_obs = {
                        'p_id': obs['p_id'],
                        'local_id': obs['local_id'],
                        'confidence': obs.get('confidence', 1.0),
                        'mention_type': 'FAMILY_NAME',
                        'value': family_name,  # Just the family part
                        'name': family_name,
                        'has_given_name': False,
                        'from_compound': True,  # Mark that this came from a compound
                    }

                    if 'translation' in obs and isinstance(obs['translation'], dict):
                        family_trans = obs['translation'].get('family_name')
                        if family_trans:
                            family_obs['translation'] = {"name": family_trans}

                    new_observations.append(family_obs)
                    family_names_created += 1

                else:
                    # For characters, convert to FAMILY_NAME (existing behavior)
                    family_obs = {
                        'p_id': obs['p_id'],
                        'local_id': obs['local_id'],
                        'confidence': obs.get('confidence', 1.0),
                        'mention_type': 'FAMILY_NAME',
                        'value': obs.get('value'),
                        'name': family_name,
                        'has_given_name': False,
                    }

                    if 'translation' in obs and isinstance(obs['translation'], dict):
                        trans = obs['translation'].get('family_name') or obs['translation'].get('name')
                        if trans:
                            family_obs['translation'] = {"name": trans}

                    new_observations.append(family_obs)
                    family_names_created += 1

            # Case 3: Only given name (or neither) - keep as PROPER_NAME
            else:
                clean_obs = {k: v for k, v in obs.items()
                             if k not in ['family_name', 'given_name', 'honorific', 'title'] or v is not None}
                new_observations.append(clean_obs)

        # Replace observations with the new list
        report['identity_observations'] = new_observations

        if verbose and (family_names_created > 0 or proper_names_split > 0):
            print(f"        [dim]Created {family_names_created} FAMILY_NAME observations[/dim]")
            if proper_names_split > 0:
                print(f"        [dim]Split {proper_names_split} PROPER_NAME observations[/dim]")

        # Deduplicate after extraction
        self._deduplicate_observations(report)

    def _filter_low_confidence_attributes(self, report: Dict[str, Any], verbose: bool,
                                      gender_threshold: float = 1.0,
                                      general_threshold: float = 0.7):
        """
        Remove low confidence attribute observations.
        Gender requires higher confidence due to its importance and difficulty to correct later.
        """
        original_count = len(report.get('attribute_observations', []))

        filtered_attributes = []
        removed_count = 0

        for obs in report.get('attribute_observations', []):
            attribute_name = obs.get('name', '')
            confidence = obs.get('confidence', 0.0)

            # Gender requires higher confidence
            if attribute_name == 'gender':
                if confidence >= gender_threshold:
                    filtered_attributes.append(obs)
                else:
                    removed_count += 1
                    if verbose:
                        local_id = obs.get('local_id', 'unknown')
                        value = obs.get('value', 'unknown')
                        print(f"      [dim]Removing low confidence gender: {local_id} as '{value}' (conf: {confidence:.1f})[/dim]")
            else:
                # Other attributes use general threshold
                if confidence >= general_threshold:
                    filtered_attributes.append(obs)
                else:
                    removed_count += 1
                    if verbose and removed_count <= 3:  # Only show first few
                        print(f"      [dim]Removing low confidence {attribute_name}: conf {confidence:.1f}[/dim]")

        report['attribute_observations'] = filtered_attributes

        if verbose and removed_count > 0:
            print(f"      [dim]Filtered {removed_count}/{original_count} low confidence attributes[/dim]")

    def _normalize_all_names(self, report: Dict[str, Any], verbose: bool):
        """
        Normalize all names using the language helper's light normalization.
        No longer does aggressive particle stripping.
        """
        names_normalized = 0

        # Normalize in identity_observations
        for obs in report.get('identity_observations', []):
            if 'name' in obs and obs['name']:
                original = obs['name']
                normalized = self.lang_helper.normalize_name(original)
                if original != normalized:
                    obs['name'] = normalized
                    names_normalized += 1
                    if verbose and names_normalized <= 5:  # Only show first few
                        print(f"      [dim]Normalized '{original}' → '{normalized}'[/dim]")

            # DON'T normalize family_name and given_name fields
            # Trust Scout's decomposition completely

        # Also normalize in glossary_terms if present
        for term in report.get('glossary_terms', []):
            if 'term_value' in term:
                original = term['term_value']
                normalized = self.lang_helper.normalize_name(original)
                if original != normalized:
                    term['term_value'] = normalized

        if verbose and names_normalized > 5:
            print(f"      [dim]... and {names_normalized - 5} more names normalized[/dim]")

    def _normalize_mention_types(self, report: Dict[str, Any]):
        """Normalize mention types like PERSON_WITH_TITLE to PROPER_NAME."""
        for obs in report.get('identity_observations', []):
            # Transform PERSON_WITH_TITLE to PROPER_NAME (it's just a scout hint)
            if obs.get('mention_type') == 'PERSON_WITH_TITLE':
                obs['mention_type'] = 'PROPER_NAME'

            # Mark PRONOUN types for removal
            if obs.get('mention_type') == 'PRONOUN':
                obs['_skip'] = True

    def _filter_low_confidence(self, report: Dict[str, Any]):
        """Remove observations below confidence threshold."""
        identity_obs = report.get('identity_observations', [])
        report['identity_observations'] = [
            obs for obs in identity_obs
            if obs.get('confidence', 1.0) >= 1.0 and not obs.get('_skip', False)
        ]

        # Clean up the _skip markers
        for obs in report['identity_observations']:
            obs.pop('_skip', None)

    def _deduplicate_observations(self, report: Dict[str, Any]):
        """Remove duplicate identity observations."""
        seen_obs = set()
        unique_obs = []

        for obs in report.get('identity_observations', []):
            key = (
                obs.get('p_id'),
                obs.get('local_id'),
                obs.get('name'),
                obs.get('mention_type')
            )
            if key not in seen_obs:
                unique_obs.append(obs)
                seen_obs.add(key)

        report['identity_observations'] = unique_obs

    def _filter_invalid_identifiers(self, report: Dict[str, Any], verbose: bool):
        """Remove identifiers that are invalid words."""
        filtered_obs = []

        for obs in report.get('identity_observations', []):
            name = obs.get('name', '').strip()

            # Skip empty names
            if not name:
                continue

            # Check against language-specific invalid words
            normalized_name = self.lang_helper.normalize_name(name)
            if name in self.invalid_words or normalized_name in self.invalid_words:
                if verbose:
                    print(f"      [dim]Filtering out invalid identifier: '{name}'[/dim]")
                continue

            # Check translation too
            translation = obs.get('translation')
            if translation:
                # Handle both string and dict translations
                trans_str = translation if isinstance(translation, str) else translation.get('name', '')
                if trans_str and trans_str.lower() in self.invalid_words:
                    if verbose:
                        print(f"      [dim]Filtering out identifier with invalid translation: '{name}' -> '{trans_str}'[/dim]")
                    continue

            filtered_obs.append(obs)

        report['identity_observations'] = filtered_obs

    def _fix_misclassified_entities(self, report: Dict[str, Any], verbose: bool):
        """Fix entities misclassified as PROPER_NAME/ALIAS when they should be ROLE."""
        # Pre-build normalized sets for faster lookup
        normalized_org_suffixes = {self.lang_helper.normalize_name(s) for s in self.org_suffixes}
        normalized_generic_titles = {self.lang_helper.normalize_name(t) for t in self.generic_titles}

        for obs in report.get('identity_observations', []):
            name = obs.get('name', '').strip()
            mention_type = obs.get('mention_type', '')

            # Check both PROPER_NAME and ALIAS types
            if mention_type not in ["PROPER_NAME", "ALIAS"]:
                continue

            # Normalize the name for checking
            normalized_name = self.lang_helper.normalize_name(name)

            # Check if the normalized name is an org suffix or generic title
            should_be_role = False
            reason = ""

            if normalized_name in normalized_org_suffixes:
                should_be_role = True
                reason = "org suffix"
            elif normalized_name in normalized_generic_titles:
                should_be_role = True
                reason = "generic title"

            if should_be_role:
                obs['mention_type'] = 'ROLE'
                if verbose:
                    print(f"      [dim]Reclassifying '{name}' from {mention_type} to ROLE ({reason})[/dim]")

    def _reclassify_locations(self, report: Dict[str, Any], verbose: bool):
        """Detect and reclassify entities that are actually locations."""
        # Build a map of local_id to entity names
        entity_names = {}
        for obs in report.get('identity_observations', []):
            local_id = obs.get('local_id')
            name = obs.get('name', '')
            if local_id and name:
                if local_id not in entity_names:
                    entity_names[local_id] = set()
                entity_names[local_id].add(name)

        # Check each entity for location indicators
        for local_entity in report.get('local_entities', []):
            local_id = local_entity.get('local_id')
            current_type = local_entity.get('entity_type')

            # Only check organizations and maybe items
            if current_type not in ['organization', 'item']:
                continue

            # Get all names for this entity
            names = entity_names.get(local_id, set())

            # Check if any name IS a location indicator or ends with one
            # Don't do substring matching in the middle of names!
            for name in names:
                is_location = False

                # Check for exact match
                if name in self.location_indicators:
                    is_location = True
                else:
                    # Check if name ends with a location indicator
                    # This handles cases like "청년길드" (Youth Guild) vs "중앙광장" (Central Plaza)
                    for indicator in self.location_indicators:
                        # Only match if it's a meaningful suffix (2+ chars to avoid false positives)
                        if len(indicator) >= 2 and name.endswith(indicator):
                            # Make sure it's not part of a longer word
                            prefix = name[:-len(indicator)]
                            if prefix:  # There's something before the indicator
                                is_location = True
                                break

                if is_location:
                    if verbose:
                        print(f"      [dim]Reclassifying entity with '{name}' from {current_type} to location[/dim]")
                    local_entity['entity_type'] = 'location'
                    break

    #def _flatten_translations(self, report: Dict[str, Any]):
    #    """
    #    Final normalization step: convert translation dicts to strings.
    #    This should be the LAST step in sanitization.
    #    """
    #    # Handle identity_observations
    #    for obs in report.get('identity_observations', []):
    #        if 'translation' in obs and isinstance(obs['translation'], dict):
    #            # Extract just the name string
    #            obs['translation'] = obs['translation'].get('name', '')

    #    # Handle glossary_terms
    #    for term in report.get('glossary_terms', []):
    #        if 'translation' in term and isinstance(term['translation'], dict):
    #            term['translation'] = term['translation'].get('name', '')

    def _flatten_translations(self, report: Dict[str, Any]):
        """
        Final normalization step: convert translation dicts to strings,
        but PRESERVE family_name translations when present.
        """
        for obs in report.get('identity_observations', []):
            if 'translation' in obs and isinstance(obs['translation'], dict):
                trans_dict = obs['translation']

                # If this has a family_name translation, preserve it separately
                if 'family_name' in trans_dict and obs.get('family_name'):
                    obs['family_translation'] = trans_dict['family_name']

                # Now flatten to just the name
                obs['translation'] = trans_dict.get('name', '')

        # Same for glossary terms
        for term in report.get('glossary_terms', []):
            if 'translation' in term and isinstance(term['translation'], dict):
                term['translation'] = term['translation'].get('name', '')

    def get_stats(self, original_report: Dict[str, Any], sanitized_report: Dict[str, Any]) -> Dict[str, int]:
        """
        Get statistics about what was changed during sanitization.
        """
        orig_obs = original_report.get('identity_observations', [])
        san_obs = sanitized_report.get('identity_observations', [])

        # Count FAMILY_NAME observations (includes both created and converted)
        family_names_in_sanitized = sum(
            1 for obs in san_obs
            if obs.get('mention_type') == 'FAMILY_NAME'
        )

        # Count original FAMILY_NAME observations
        family_names_in_original = sum(
            1 for obs in orig_obs
            if obs.get('mention_type') == 'FAMILY_NAME'
        )

        stats = {
            'observations_removed': len(orig_obs) - len(san_obs) + (family_names_in_sanitized - family_names_in_original),
            'family_names_created': family_names_in_sanitized - family_names_in_original,
            'family_names_harmonized': sum(
                1 for obs in san_obs
                if obs.get('mention_type') == 'FAMILY_NAME' and
                any(o.get('name') == obs.get('name') and o.get('mention_type') == 'PROPER_NAME'
                    for o in orig_obs)
            ),
            'pronouns_removed': sum(1 for obs in orig_obs if obs.get('mention_type') == 'PRONOUN'),
            'low_confidence_removed': sum(1 for obs in orig_obs if obs.get('confidence', 1.0) < 1.0),
            'reclassified_to_role': sum(
                1 for obs in san_obs
                if obs.get('mention_type') == 'ROLE' and
                any(o.get('name') == obs.get('name') and o.get('mention_type') in ['PROPER_NAME', 'PERSON_WITH_TITLE']
                    for o in orig_obs)
            ),
            'entities_reclassified_to_location': sum(
                1 for e in sanitized_report.get('local_entities', [])
                if e.get('entity_type') == 'location' and
                any(o.get('local_id') == e.get('local_id') and o.get('entity_type') != 'location'
                    for o in original_report.get('local_entities', []))
            )
        }

        return stats


def load_and_sanitize_scout_report(report_path, lang_helper: LanguageHelper, verbose: bool = True):
    """
    Convenience function to load and sanitize a scout report.

    Args:
        report_path: Path to the scout report JSON file
        lang_helper: Language-specific helper
        verbose: Whether to print sanitization actions

    Returns:
        Sanitized scout report dictionary
    """
    import json

    with open(report_path, 'r', encoding='utf-8') as f:
        raw_report = json.load(f)

    sanitizer = ScoutReportSanitizer(lang_helper)

    if verbose:
        print("    - Sanitizing scout report...")

    sanitized = sanitizer.sanitize(raw_report, verbose)

    if verbose:
        stats = sanitizer.get_stats(raw_report, sanitized)
        if any(v > 0 for v in stats.values()):
            print(f"      [dim]Sanitization summary:[/dim]")
            if stats['family_names_created'] > 0:
                print(f"        [dim]Created {stats['family_names_created']} FAMILY_NAME observations[/dim]")
            if stats['observations_removed'] > 0:
                print(f"        [dim]Removed {stats['observations_removed']} invalid observations[/dim]")
            if stats['reclassified_to_role'] > 0:
                print(f"        [dim]Reclassified {stats['reclassified_to_role']} to ROLE[/dim]")

    return sanitized
