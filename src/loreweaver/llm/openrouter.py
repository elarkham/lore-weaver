# src/loreweaver/llm/openrouter.py
import asyncio
import json
from typing import List, AsyncIterator
from openai import AsyncOpenAI

from loreweaver.llm import JobStatus, LLMProvider, LLMJob, LLMResult, JobProgress, ProviderType


class OpenRouterProvider(LLMProvider):
    """OpenRouter implementation using parallel async requests."""

    def __init__(self, model_name: str, api_key: str, max_concurrent: int = 10, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        self.max_concurrent = max_concurrent
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.STREAMING

    @staticmethod
    def _strip_markdown_json(content: str) -> str:
        """Remove markdown code block wrapper if present."""
        content = content.strip()
        if content.startswith('```'):
            # Remove opening fence (```json or ```)
            lines = content.split('\n')
            lines = lines[1:]  # Skip first line
            # Remove closing fence if present
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            content = '\n'.join(lines)
        return content.strip()

    async def _process_single_job(self, job: LLMJob) -> LLMResult:
        """Process a single job."""
        try:
            # Build messages for the API
            messages = []
            if job.system_prompt:
                messages.append({"role": "system", "content": job.system_prompt})
            messages.append({"role": "user", "content": job.user_prompt})

            # Prepare kwargs
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "temperature": job.temperature,
                "max_tokens": job.max_tokens,
                "extra_headers": {
                    "HTTP-Referer": "https://loreweaver.dev",
                    "X-Title": "LoreWeaver"
                },
                #"extra_body": {
                #    # Optional: Force specific providers (ordered by preference)
                #    "provider": {
                #        "order": ["google-vertex"],  # Provider preference
                #        "allow_fallbacks": False  # Prevent fallback to other providers
                #    }
                #}
            }

            if job.response_format == "json":
                kwargs["response_format"] = {"type": "json_object"}

            # Make the API call
            completion = await self.client.chat.completions.create(**kwargs)
            content = completion.choices[0].message.content

            # Strip markdown wrapper if present
            content = self._strip_markdown_json(content)

            return LLMResult(job_id=job.job_id, content=content)

        except Exception as e:
            return LLMResult(job_id=job.job_id, content="", error=str(e))


    async def process_jobs(
        self,
        jobs: List[LLMJob]
    ) -> AsyncIterator[JobProgress | LLMResult]:
        """Process jobs in parallel with progress updates."""
        total = len(jobs)
        completed = 0

        # Initial progress - use enum
        yield JobProgress(
            job_id="batch",
            status=JobStatus.PROCESSING,  # Changed
            total=total,
            completed=0
        )

        # Process with semaphore for rate limiting
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def process_with_semaphore(job: LLMJob):
            async with semaphore:
                return await self._process_single_job(job)

        # Create all tasks
        tasks = [asyncio.create_task(process_with_semaphore(job)) for job in jobs]

        # Process as they complete
        for task in asyncio.as_completed(tasks):
            result = await task
            completed += 1
            yield result

            # Use enum
            yield JobProgress(
                job_id="batch",
                status=JobStatus.PROCESSING,  # Changed
                total=total,
                completed=completed
            )

        # Final progress
        yield JobProgress(
            job_id="batch",
            status=JobStatus.COMPLETED,  # Changed
            total=total,
            completed=total
        )
