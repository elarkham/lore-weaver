# src/loreweaver/models.py
"""
Core data models for the LoreWeaver knowledge base system.

These models define the structure for tracking entities and their
identifiers across chapters in the translation pipeline.
"""

from typing import Dict, List, Optional, Any, Literal
from pydantic import BaseModel, Field


# ============================================================================
# KNOWLEDGE BASE MODELS
# ============================================================================

class KBIdentifier(BaseModel):
    """
    Represents a single identifier (name, alias, or role) for an entity.

    Identifiers are weighted to track confidence and recency of use,
    allowing the system to prefer more commonly used or recently seen names.
    """
    #type: Literal['PROPER_NAME', 'ALIAS', 'ROLE', 'PRONOUN']
    type: str
    value: str
    weight: float = 1.0
    last_seen_chapter: int = 0


class KBEntity(BaseModel):
    """
    Represents a tracked entity in the knowledge base.

    Entities can be characters, creatures, organizations, locations, items,
    or concepts. Each entity maintains a list of all identifiers used to
    reference it, along with attributes like gender for characters.
    """
    canonical_ref: Optional[str] = None

    # Core entity properties
    type: Literal['character', 'creature', 'organization', 'location', 'item', 'concept']
    primary_identifier_type: Literal['PROPER_NAME', 'ALIAS', 'ROLE', 'FAMILY_NAME'] = 'ROLE'

    # Attributes (e.g., gender for characters/creatures)
    attributes: Dict[str, Any] = Field(default_factory=dict)

    # Identifiers and references
    identifiers: List[KBIdentifier] = Field(default_factory=list)

    # Tracking information
    first_seen_chapter: int = 0
    last_seen_chapter: int = 0


class KnowledgeBase(BaseModel):
    """
    The main knowledge base containing all tracked entities and glossary terms.
    """
    entities: Dict[str, KBEntity] = Field(
        default_factory=dict,
        description="All entities indexed by global ID"
    )
    glossary: Dict[str, Dict[str, Any]] = Field(  # Changed from Dict[str, str]
        default_factory=dict,
        description="Translation glossary for consistent terms"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="KB statistics and processing metadata"
    )
