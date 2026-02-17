# src/loreweaver/llm/__init__.py
from abc import ABC, abstractmethod
from typing import List, Optional, AsyncIterator, Dict, Any
from dataclasses import dataclass
from pathlib import Path
from enum import Enum


class JobStatus(Enum):
    """Status types for job progress."""
    SUBMITTING = "submitting"
    PROCESSING = "processing"
    RESUMING = "resuming"      # New: Indicates resuming existing batch
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProviderType(Enum):
    """Provider execution model."""
    STREAMING = "streaming"    # Real-time parallel (OpenRouter)
    BATCH = "batch"           # Submit-and-wait (Anthropic Batch, Gemini Batch)


@dataclass
class LLMJob:
    """A single job/request to process."""
    job_id: str
    system_prompt: Optional[str] = None
    user_prompt: str = None
    cache_control: Optional[dict] = None
    temperature: float = 1.0
    max_tokens: int = 0
    response_format: Optional[str] = None

    # New: Optional metadata that can be used for state management
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class LLMResult:
    """Result from a completed job."""
    job_id: str
    content: str
    error: Optional[str] = None

    # New: Optional metadata from the provider
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class JobProgress:
    """Progress update for jobs."""
    job_id: str
    status: JobStatus  # Changed from str to enum
    total: int
    completed: int

    # New: Optional context about what's happening
    message: Optional[str] = None

    # New: For batch providers, include batch_id
    batch_id: Optional[str] = None


@dataclass
class BatchInfo:
    """Information about a batch (for restoration)."""
    batch_id: str
    job_ids: List[str]
    created_at: str
    status: JobStatus
    completed_count: int
    total_count: int
    provider_data: Optional[Dict[str, Any]] = None  # Provider-specific data


class LLMProvider(ABC):
    """Base class for LLM providers with progress tracking."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        state_dir: Optional[Path] = None,  # New: Optional state directory
        **kwargs
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.state_dir = state_dir
        self.config = kwargs

    @property
    @abstractmethod
    def provider_type(self) -> ProviderType:
        """Return the provider execution model."""
        pass

    @abstractmethod
    async def process_jobs(
        self,
        jobs: List[LLMJob]
    ) -> AsyncIterator[JobProgress | LLMResult]:
        """
        Process jobs and yield progress updates and results as they complete.

        Yields:
            JobProgress: Status updates (can include batch_id for restoration)
            LLMResult: Completed job results
        """
        pass

    # New: Optional batch restoration methods

    def supports_restoration(self) -> bool:
        """Whether this provider supports batch restoration."""
        return False

    async def find_restorable_batch(
        self,
        jobs: List[LLMJob]
    ) -> Optional[BatchInfo]:
        """
        Check if there's an incomplete batch matching these jobs.
        Only needs to be implemented by batch providers.

        Returns:
            BatchInfo if a matching incomplete batch is found, None otherwise
        """
        return None

    async def cancel_batch(self, batch_id: str) -> bool:
        """
        Cancel a batch if supported.

        Returns:
            True if cancelled successfully, False otherwise
        """
        return False
