# src/loreweaver/language_helpers/__init__.py
from abc import ABC, abstractmethod
from typing import Set, Tuple, List, Optional

class LanguageHelper(ABC):
    """Abstract base class for language-specific operations."""

    @abstractmethod
    def get_invalid_identifiers(self) -> Set[str]:
        """Returns a set of words that should never be considered as identifiers."""
        pass

    @abstractmethod
    def get_generic_titles(self) -> Set[str]:
        """Returns a set of generic titles that should be ROLE, not PROPER_NAME."""
        pass

    @abstractmethod
    def get_organization_suffixes(self) -> Set[str]:
        """Returns a set of generic organization terms that shouldn't be proper names alone."""
        pass

    @abstractmethod
    def get_location_indicators(self) -> Set[str]:
        """Returns words that indicate something is likely a location, not an organization."""
        pass

    @abstractmethod
    def is_name_subset(self, name1: str, name2: str) -> bool:
        """Checks if two names might refer to the same person."""
        pass

    @abstractmethod
    def normalize_name(self, name: str) -> str:
        """Normalizes a name for comparison purposes, including unicode normalization."""
        pass

    @abstractmethod
    def extract_family_and_given_names(self, full_name: str) -> Tuple[Optional[str], str]:
        """
        Extracts family name and given name from a full name.
        Returns (family_name, given_name) where family_name can be None.
        """
        pass

    @abstractmethod
    def get_compound_suffixes(self) -> Set[str]:
        """Returns compound suffixes that indicate variants of a base name."""
        pass

    def extract_base_and_suffix(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Extract base name and suffix from compound terms.
        Uses language-specific suffix sets but common extraction logic.
        """
        # Combine all suffix types
        all_suffixes = (
            self.get_compound_suffixes() |
            self.get_organization_suffixes()
        )

        # Check longest suffixes first to catch compound suffixes
        for suffix in sorted(all_suffixes, key=len, reverse=True):
            if text.endswith(suffix) and len(text) > len(suffix):
                return (text[:-len(suffix)], suffix)

        return (None, None)


def get_language_helper(language_code: str) -> LanguageHelper:
    """Factory function to get the appropriate language helper."""
    if language_code == 'ko':
        from .korean import KoreanHelper
        return KoreanHelper()
    elif language_code == 'ja':
        from .japanese import JapaneseHelper
        return JapaneseHelper()
    else:
        from .default import DefaultHelper
        return DefaultHelper()
