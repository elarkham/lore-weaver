# src/loreweaver/language_helpers/default.py
import unicodedata
from typing import Set, Tuple, Optional
from . import LanguageHelper

class DefaultHelper(LanguageHelper):
    """Default language helper for unsupported languages."""

    def get_invalid_identifiers(self) -> Set[str]:
        """Basic set of invalid identifiers."""
        return {
            # English pronouns as a baseline
            'i', 'me', 'my', 'mine', 'you', 'your', 'yours',
            'he', 'him', 'his', 'she', 'her', 'hers',
            'it', 'its', 'we', 'us', 'our', 'ours',
            'they', 'them', 'their', 'theirs'
        }

    def get_generic_titles(self) -> Set[str]:
        """Basic set of generic titles."""
        return {
            'king', 'queen', 'prince', 'princess',
            'lord', 'lady', 'sir', 'madam',
            'mr', 'mrs', 'ms', 'miss', 'dr'
        }

    def get_organization_suffixes(self) -> Set[str]:
        """Generic organization terms in English."""
        return {
            'guild', 'clan', 'party', 'team', 'group',
            'company', 'corporation', 'inc', 'llc', 'ltd'
        }

    def get_location_indicators(self) -> Set[str]:
        """English words indicating locations."""
        return {
            # Stores/shops
            'store', 'shop', 'market', 'mart', 'mall',
            'boutique', 'outlet', 'emporium',
            # Food/drink
            'restaurant', 'cafe', 'bar', 'pub', 'tavern',
            'diner', 'bistro', 'cafeteria', 'bakery',
            # Lodging
            'hotel', 'motel', 'inn', 'hostel', 'lodge',
            # Workshops/offices
            'smithy', 'forge', 'workshop', 'office', 'studio',
            'laboratory', 'lab', 'factory',
            # Public buildings
            'hospital', 'clinic', 'school', 'university', 'library',
            'bank', 'museum', 'gallery', 'theater', 'cinema',
            # Public spaces
            'park', 'square', 'plaza', 'street', 'avenue',
            'road', 'lane', 'path', 'station', 'terminal'
        }

    def get_compound_suffixes(self) -> Set[str]:
        """compound suffixes that indicate variants of a base name."""
        return Set()

    def is_name_subset(self, name1: str, name2: str) -> bool:
        """Simple substring matching."""
        n1 = self.normalize_name(name1)
        n2 = self.normalize_name(name2)
        return n1 in n2 or n2 in n1

    def normalize_name(self, name: str) -> str:
        """Basic normalization with unicode NFC normalization."""
        return unicodedata.normalize('NFC', name.strip().lower())

    def extract_family_and_given_names(self, full_name: str) -> Tuple[Optional[str], str]:
        """Simple space-based splitting."""
        parts = full_name.strip().split()
        if len(parts) >= 2:
            return (parts[0], ' '.join(parts[1:]))
        return (None, full_name)
