# src/loreweaver/llm/anthropic_batch.py
import asyncio
import json
from typing import List, AsyncIterator, Optional, Dict, Any
from pathlib import Path
from datetime import datetime

from anthropic import Anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from . import (
    LLMProvider,
    LLMJob,
    LLMResult,
    JobProgress,
    BatchInfo,
    JobStatus,
    ProviderType
)


class AnthropicBatchProvider(LLMProvider):
    """
    Anthropic Batch API implementation with automatic crash recovery.

    This provider submits all jobs as a single batch to Anthropic's Batch API,
    then polls for completion. If interrupted, it can automatically resume
    monitoring an existing batch when given the same job IDs.

    Features:
    - Automatic batch restoration on crash/interrupt
    - State persistence for recovery
    - Progress updates via polling
    - Batch cancellation support
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        state_dir: Optional[Path] = None,
        poll_interval: int = 30,
        **kwargs
    ):
        """
        Initialize the Anthropic Batch provider.

        Args:
            model_name: The Anthropic model name (e.g., "claude-sonnet-4-5-20250929")
            api_key: Anthropic API key
            state_dir: Directory to save batch state files for recovery
            poll_interval: Seconds between status checks (default: 30)
        """
        super().__init__(model_name, api_key, state_dir=state_dir, **kwargs)
        self.client = Anthropic(api_key=api_key)
        self.poll_interval = poll_interval

        if state_dir:
            state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider_type(self) -> ProviderType:
        """Return the provider execution model."""
        return ProviderType.BATCH

    def supports_restoration(self) -> bool:
        """Whether this provider supports batch restoration."""
        return True

    # --- State Management ---

    def _get_batch_state_path(self, batch_id: str) -> Optional[Path]:
        """Get the file path for a batch's state file."""
        if not self.state_dir:
            return None
        return self.state_dir / f"scout_batch_{batch_id}.json"

    def _save_batch_state(self, batch_id: str, state: Dict[str, Any]):
        """Save batch state to disk for crash recovery."""
        if not self.state_dir:
            return

        state_path = self._get_batch_state_path(batch_id)
        if state_path:
            with open(state_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

    def _load_batch_state(self, batch_id: str) -> Optional[Dict[str, Any]]:
        """Load existing batch state from disk."""
        if not self.state_dir:
            return None

        state_path = self._get_batch_state_path(batch_id)
        if state_path and state_path.exists():
            with open(state_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    # --- Batch Restoration ---

    async def find_restorable_batch(
        self,
        jobs: List[LLMJob]
    ) -> Optional[BatchInfo]:
        """
        Check for an incomplete batch matching these job IDs.

        This searches through saved state files to find a batch that:
        1. Has the same set of job IDs
        2. Is still processing (not completed/failed)
        3. Still exists on Anthropic's servers

        Returns:
            BatchInfo if a matching batch is found, None otherwise
        """
        if not self.state_dir:
            return None

        job_ids = {job.job_id for job in jobs}

        # Search through all saved batch states
        for state_file in self.state_dir.glob("scout_batch_*.json"):
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)

                # Skip completed/failed batches
                status_str = state.get("status", "")
                if status_str not in ["processing", "submitted"]:
                    continue

                # Check if job IDs match exactly
                saved_jobs = set(state.get("job_ids", []))
                if saved_jobs != job_ids:
                    continue

                # Verify batch still exists on server
                batch_id = state["batch_id"]
                try:
                    batch = self.client.beta.messages.batches.retrieve(batch_id)

                    # Only restore if actually still processing
                    if batch.processing_status in ["in_progress", "processing"]:
                        return BatchInfo(
                            batch_id=batch_id,
                            job_ids=list(saved_jobs),
                            created_at=state.get("created_at", ""),
                            status=JobStatus.PROCESSING,
                            completed_count=batch.request_counts.succeeded,
                            total_count=state["total_count"],
                            provider_data={
                                "anthropic_status": batch.processing_status,
                                "failed_count": batch.request_counts.errored
                            }
                        )
                except Exception:
                    # Batch doesn't exist on server anymore, skip
                    continue

            except Exception:
                # Corrupted state file, skip
                continue

        return None

    async def cancel_batch(self, batch_id: str) -> bool:
        """
        Cancel a batch on Anthropic's servers.

        Args:
            batch_id: The batch ID to cancel

        Returns:
            True if successfully cancelled, False otherwise
        """
        try:
            self.client.beta.messages.batches.cancel(batch_id)

            # Update state file to reflect cancellation
            if self.state_dir:
                state_path = self._get_batch_state_path(batch_id)
                if state_path and state_path.exists():
                    state = self._load_batch_state(batch_id) or {}
                    state["status"] = JobStatus.CANCELLED.value
                    state["cancelled_at"] = datetime.now().isoformat()
                    self._save_batch_state(batch_id, state)

            return True
        except Exception:
            return False

    # --- Content Processing ---

    @staticmethod
    def _strip_markdown_json(content: str) -> str:
        """
        Remove markdown code block wrapper if present.

        Claude sometimes wraps JSON in ```json...``` blocks.
        This strips those wrappers to get clean JSON.
        """
        content = content.strip()
        if content.startswith('```'):
            lines = content.split('\n')
            # Remove opening fence (```json or ```)
            lines = lines[1:]
            # Remove closing fence if present
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            content = '\n'.join(lines)
        return content.strip()

    # --- Batch Operations ---

    async def _submit_batch(self, jobs: List[LLMJob]) -> str:
        """
        Submit a new batch to Anthropic and save initial state.

        Args:
            jobs: List of jobs to process

        Returns:
            The batch ID from Anthropic
        """
        # Prepare batch requests
        requests = []

        for job in jobs:
            # Build the request parameters
            params = MessageCreateParamsNonStreaming(
                model=self.model_name,
                max_tokens=job.max_tokens if job.max_tokens > 0 else 64000,
                temperature=job.temperature,
                messages=[
                    {
                        "role": "user",
                        "content": job.user_prompt
                    }
                ]
            )

            # Add system prompt with cache_control if provided
            if job.system_prompt:
                if job.cache_control:
                    # Use cache_control for system prompt (cost savings)
                    params["system"] = [
                        {
                            "type": "text",
                            "text": job.system_prompt,
                            "cache_control": job.cache_control
                        }
                    ]
                else:
                    # No caching
                    params["system"] = job.system_prompt

            # Create the batch request
            request = Request(
                custom_id=job.job_id,
                params=params
            )
            requests.append(request)

        # Submit to Anthropic
        batch = self.client.beta.messages.batches.create(requests=requests)
        batch_id = batch.id

        # Save initial state
        batch_state = {
            "batch_id": batch_id,
            "created_at": datetime.now().isoformat(),
            "job_ids": [job.job_id for job in jobs],
            "status": JobStatus.PROCESSING.value,
            "completed_count": 0,
            "total_count": len(jobs),
            "model": self.model_name
        }
        self._save_batch_state(batch_id, batch_state)

        return batch_id

    async def _monitor_and_retrieve(
        self,
        batch_id: str,
        total: int,
        jobs: List[LLMJob]
    ) -> AsyncIterator[JobProgress | LLMResult]:
        """
        Monitor a batch until completion and yield results.

        This polls Anthropic's API periodically to check status,
        yielding progress updates. When complete, it retrieves
        all results and yields them.

        Args:
            batch_id: The batch ID to monitor
            total: Total number of jobs in batch
            jobs: Original job list (for reference)

        Yields:
            JobProgress: Progress updates during polling
            LLMResult: Final results when batch completes
        """
        last_completed = 0

        while True:
            try:
                # Check batch status
                batch = self.client.beta.messages.batches.retrieve(batch_id)
                completed = batch.request_counts.succeeded
                failed = batch.request_counts.errored

                # Yield progress if count changed
                if completed > last_completed:
                    yield JobProgress(
                        job_id="batch",
                        status=JobStatus.PROCESSING,
                        total=total,
                        completed=completed,
                        batch_id=batch_id,
                        message=f"{completed}/{total} complete" + (f", {failed} failed" if failed > 0 else "")
                    )
                    last_completed = completed

                # Update state file
                if self.state_dir:
                    state = self._load_batch_state(batch_id) or {}
                    state["completed_count"] = completed
                    state["failed_count"] = failed
                    state["status"] = JobStatus.PROCESSING.value
                    state["last_updated"] = datetime.now().isoformat()
                    self._save_batch_state(batch_id, state)

                # Check if batch is complete
                if batch.processing_status == "ended":
                    # Retrieve all results
                    results_iter = self.client.beta.messages.batches.results(batch_id)

                    for result in results_iter:
                        if result.result.type == "succeeded":
                            # Extract and clean content
                            content = result.result.message.content[0].text
                            content = self._strip_markdown_json(content)

                            yield LLMResult(
                                job_id=result.custom_id,
                                content=content,
                                metadata={
                                    "batch_id": batch_id,
                                    "model": result.result.message.model
                                }
                            )
                        else:
                            # Handle error
                            error_obj = result.result.error
                            error_msg = self._extract_error_message(error_obj)

                            yield LLMResult(
                                job_id=result.custom_id,
                                content="",
                                error=error_msg,
                                metadata={"batch_id": batch_id}
                            )

                    # Final progress
                    yield JobProgress(
                        job_id="batch",
                        status=JobStatus.COMPLETED,
                        total=total,
                        completed=total,
                        batch_id=batch_id,
                        message="Batch complete"
                    )

                    # Mark batch as complete in state
                    if self.state_dir:
                        state = self._load_batch_state(batch_id) or {}
                        state["status"] = JobStatus.COMPLETED.value
                        state["completed_at"] = datetime.now().isoformat()
                        self._save_batch_state(batch_id, state)

                    break

                elif batch.processing_status in ["failed", "expired", "canceled"]:
                    # Batch failed - yield error status
                    yield JobProgress(
                        job_id="batch",
                        status=JobStatus.FAILED,
                        total=total,
                        completed=completed,
                        batch_id=batch_id,
                        message=f"Batch {batch.processing_status}"
                    )

                    # Update state
                    if self.state_dir:
                        state = self._load_batch_state(batch_id) or {}
                        state["status"] = JobStatus.FAILED.value
                        state["failure_reason"] = batch.processing_status
                        state["failed_at"] = datetime.now().isoformat()
                        self._save_batch_state(batch_id, state)

                    break

                # Wait before next poll
                await asyncio.sleep(self.poll_interval)

            except KeyboardInterrupt:
                # User interrupted - save state and re-raise
                if self.state_dir:
                    state = self._load_batch_state(batch_id) or {}
                    state["interrupted_at"] = datetime.now().isoformat()
                    self._save_batch_state(batch_id, state)
                raise

            except Exception as e:
                # Polling error - yield error progress but continue trying
                yield JobProgress(
                    job_id="batch",
                    status=JobStatus.PROCESSING,
                    total=total,
                    completed=last_completed,
                    batch_id=batch_id,
                    message=f"Polling error: {e}"
                )
                # Back off on errors
                await asyncio.sleep(self.poll_interval * 2)

    @staticmethod
    def _extract_error_message(error_obj: Any) -> str:
        """
        Extract a readable error message from Anthropic's error object.

        The error structure can vary, so we try multiple approaches.
        """
        # Try different ways to get the error message
        if hasattr(error_obj, 'message'):
            return error_obj.message
        elif hasattr(error_obj, 'type'):
            return f"Error type: {error_obj.type}"
        elif hasattr(error_obj, 'error'):
            if hasattr(error_obj.error, 'message'):
                return error_obj.error.message
            elif hasattr(error_obj.error, 'type'):
                return f"Error type: {error_obj.error.type}"
            else:
                return str(error_obj.error)
        elif hasattr(error_obj, '__dict__'):
            return f"Error: {error_obj.__dict__}"
        else:
            return str(error_obj)

    # --- Main Interface ---

    async def process_jobs(
        self,
        jobs: List[LLMJob]
    ) -> AsyncIterator[JobProgress | LLMResult]:
        """
        Process jobs via Anthropic Batch API with automatic restoration.

        Flow:
        1. Check if there's an incomplete batch matching these jobs
        2. If found, resume monitoring that batch
        3. If not found, submit a new batch
        4. Poll for completion, yielding progress updates
        5. Yield all results when complete

        Args:
            jobs: List of jobs to process

        Yields:
            JobProgress: Status updates during processing
            LLMResult: Individual job results when complete
        """
        if not jobs:
            return

        total = len(jobs)

        # Check for restorable batch
        batch_info = await self.find_restorable_batch(jobs)

        if batch_info:
            # Resume existing batch
            batch_id = batch_info.batch_id

            yield JobProgress(
                job_id="batch",
                status=JobStatus.RESUMING,
                total=total,
                completed=batch_info.completed_count,
                batch_id=batch_id,
                message=f"Resuming batch {batch_id[:8]}"
            )

        else:
            # Submit new batch
            yield JobProgress(
                job_id="batch",
                status=JobStatus.SUBMITTING,
                total=total,
                completed=0,
                message="Submitting new batch to Anthropic"
            )

            batch_id = await self._submit_batch(jobs)

            yield JobProgress(
                job_id="batch",
                status=JobStatus.PROCESSING,
                total=total,
                completed=0,
                batch_id=batch_id,
                message=f"Batch {batch_id[:8]} submitted"
            )

        # Monitor until complete and yield results
        async for item in self._monitor_and_retrieve(batch_id, total, jobs):
            yield item
