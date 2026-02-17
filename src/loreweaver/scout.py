# src/loreweaver/modules/scout.py
"""
Scout Report Generator - Analyzes novel structure and content.

This module generates comprehensive JSON reports for each chapter, including:
- Character identification and relationships
- Location tracking
- Plot events and progression
- Time references
- Content warnings and themes
- Style analysis
"""

import asyncio
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from jinja2 import Environment, FileSystemLoader
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from loreweaver.config import app_settings
from loreweaver.paths import ProjectPaths
from loreweaver.llm import (
    LLMProvider,
    LLMJob,
    LLMResult,
    JobProgress,
    JobStatus,
    ProviderType
)
from loreweaver.llm.anthropic_batch import AnthropicBatchProvider

console = Console()

# Anthropic model for scout reports
SCOUT_MODEL_NAME = "claude-sonnet-4-5-20250929"

def _get_provider(project_paths: ProjectPaths) -> LLMProvider:
    """
    Create and return the appropriate LLM provider for scout reports.

    Currently uses Anthropic Batch API for cost-effective analysis.

    Args:
        project_paths: Project paths configuration

    Returns:
        Configured LLM provider
    """
    return AnthropicBatchProvider(
        model_name=SCOUT_MODEL_NAME,
        api_key=app_settings.ANTHROPIC_API_KEY,
        state_dir=project_paths.batch_state,
        poll_interval=30  # Check every 30 seconds
    )


def _load_template(template_name: str) -> str:
    """
    Load a Jinja2 template from the repository's prompts directory.

    Args:
        template_name: Name of the template file

    Returns:
        Rendered template string
    """
    # Get the prompts directory relative to this module
    # scout.py is in src/loreweaver/modules/scout.py (or src/loreweaver/scout.py)
    # prompts/ is at the repo root
    module_dir = Path(__file__).parent

    # If scout.py is in src/loreweaver/modules/
    prompts_dir = module_dir.parent.parent.parent / "prompts"

    # If scout.py is in src/loreweaver/
    if not prompts_dir.exists():
        prompts_dir = module_dir.parent.parent / "prompts"

    if not prompts_dir.exists():
        raise FileNotFoundError(f"Prompts directory not found. Looked in: {prompts_dir}")

    env = Environment(loader=FileSystemLoader(prompts_dir))
    template = env.get_template(template_name)
    return template.render()


def _get_chapter_text(project_paths: ProjectPaths, chapter_id: int) -> Optional[str]:
    """
    Read the normalized HTML for a chapter.

    Args:
        project_paths: Project paths configuration
        chapter_id: Chapter identifier (e.g., 1, 2, 3)

    Returns:
        Chapter text or None if not found
    """
    chapter_path = project_paths.get_normalized_html_path(chapter_id)

    if not chapter_path.exists():
        console.print(f"[yellow]Warning: Chapter {chapter_id} not found at {chapter_path}[/yellow]")
        return None

    try:
        with open(chapter_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        console.print(f"[red]Error reading chapter {chapter_id}: {e}[/red]")
        return None

def _create_scout_jobs(
    project_paths: ProjectPaths,
    chapter_ids: List[int],
    system_prompt: str
) -> List[LLMJob]:
    """
    Create LLM jobs for scout analysis of chapters.

    Args:
        project_paths: Project paths configuration
        chapter_ids: List of chapter IDs to analyze (integers)
        system_prompt: The scout analysis prompt (static)

    Returns:
        List of LLM jobs ready for processing
    """
    jobs = []

    for chapter_id in chapter_ids:
        # Read chapter content
        chapter_text = _get_chapter_text(project_paths, chapter_id)

        if not chapter_text:
            continue

        # Create user prompt (just the chapter text)
        user_prompt = f"""Analyze this chapter and provide a detailed JSON report:

{chapter_text}"""

        # Create job with cache_control for system prompt
        job = LLMJob(
            job_id=f"chapter_{chapter_id:04d}",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            cache_control={"type": "ephemeral"},  # Cache the system prompt
            temperature=1.0,
            max_tokens=64000,
            metadata={"chapter_id": chapter_id}
        )
        jobs.append(job)

    return jobs


def _parse_scout_result(content: str, chapter_id: int) -> Optional[Dict[str, Any]]:
    """
    Parse the JSON response from the scout analysis.

    Args:
        content: Raw JSON string from LLM
        chapter_id: Chapter identifier for error reporting

    Returns:
        Parsed JSON dict or None if parsing failed
    """
    try:
        data = json.loads(content)
        return data
    except json.JSONDecodeError as e:
        console.print(f"[red]Failed to parse JSON for chapter {chapter_id}: {e}[/red]")
        console.print(f"[dim]Content preview: {content[:200]}...[/dim]")
        return None


async def generate_scout_reports(
    project_paths: ProjectPaths,
    chapter_ids: List[int],
    force_regenerate: bool = False
) -> Dict[int, bool]:
    """
    Generate scout reports for the specified chapters.

    This submits all chapters as a batch to Anthropic's Batch API,
    which is more cost-effective than individual API calls.

    If interrupted (crash or Ctrl+C), the batch continues processing
    on Anthropic's servers. Re-running with the same chapters will
    automatically resume monitoring the existing batch.

    Args:
        project_paths: Project paths configuration
        chapter_ids: List of chapter IDs to analyze (integers)
        force_regenerate: If True, regenerate even if reports exist

    Returns:
        Dict mapping chapter_id to success boolean
    """
    # Filter out chapters that already have reports (unless forcing)
    if not force_regenerate:
        chapters_to_process = []
        for chapter_id in chapter_ids:
            report_path = project_paths.get_scout_report_path(chapter_id)
            if not report_path.exists():
                chapters_to_process.append(chapter_id)
            else:
                console.print(f"[dim]Skipping chapter {chapter_id} (report exists)[/dim]")

        if not chapters_to_process:
            console.print("[green]All chapters already have scout reports[/green]")
            return {ch: True for ch in chapter_ids}

        chapter_ids = chapters_to_process

    # Load the scout prompt template
    system_prompt = _load_template("scout_prompt.jinja2")

    # Create jobs for all chapters
    console.print(f"\n[cyan]Preparing scout analysis for {len(chapter_ids)} chapters...[/cyan]")
    jobs = _create_scout_jobs(project_paths, chapter_ids, system_prompt)

    if not jobs:
        console.print("[yellow]No valid chapters to process[/yellow]")
        return {ch: False for ch in chapter_ids}

    # Get provider
    provider = _get_provider(project_paths)

    # Process jobs with progress tracking
    results: Dict[str, LLMResult] = {}
    total = len(jobs)
    task = None

    console.print(f"[cyan]Processing {total} chapters via {provider.provider_type.value} mode[/cyan]")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:

            async for item in provider.process_jobs(jobs):
                if isinstance(item, JobProgress):
                    # Handle progress updates
                    if item.status == JobStatus.RESUMING:
                        console.print(f"\n[yellow]⏸️  Resuming incomplete batch: {item.batch_id[:12]}...[/yellow]")
                        console.print(f"[yellow]   Progress: {item.completed}/{item.total} chapters[/yellow]")

                    if task is None:
                        description = item.message or "Processing chapters"
                        task = progress.add_task(description, total=item.total)
                    else:
                        if item.message:
                            progress.update(task, description=item.message)
                        progress.update(task, completed=item.completed)

                    # Show batch ID on first progress
                    if item.batch_id and item.status == JobStatus.PROCESSING and item.completed == 0:
                        console.print(f"[dim]Batch ID: {item.batch_id}[/dim]")

                elif isinstance(item, LLMResult):
                    # Store result
                    results[item.job_id] = item

        console.print(f"\n[green]✓ Received {len(results)} results from provider[/green]")

    except KeyboardInterrupt:
        console.print("\n[yellow]⏸️  Interrupted! Batch is still processing on Anthropic's servers.[/yellow]")
        console.print("[yellow]   Run the same command again to resume monitoring.[/yellow]")
        return {ch: False for ch in chapter_ids}

    except Exception as e:
        console.print(f"\n[red]Error during batch processing: {e}[/red]")
        return {ch: False for ch in chapter_ids}

    # Process and save results
    console.print("\n[cyan]Saving scout reports...[/cyan]")
    success_map = {}

    for chapter_id in chapter_ids:
        job_id = f"chapter_{chapter_id:04d}"
        result = results.get(job_id)

        if not result:
            console.print(f"[red]✗ Chapter {chapter_id}: No result received[/red]")
            success_map[chapter_id] = False
            continue

        if result.error:
            console.print(f"[red]✗ Chapter {chapter_id}: {result.error}[/red]")
            success_map[chapter_id] = False
            continue

        # Parse JSON response
        report_data = _parse_scout_result(result.content, chapter_id)

        if not report_data:
            console.print(f"[red]✗ Chapter {chapter_id}: Failed to parse JSON[/red]")
            success_map[chapter_id] = False
            continue

        # Add metadata
        report_data["_metadata"] = {
            "chapter_id": chapter_id,
            "generated_at": datetime.now().isoformat(),
            "model": SCOUT_MODEL_NAME,
            "batch_id": result.metadata.get("batch_id") if result.metadata else None
        }

        # Save report
        report_path = project_paths.get_scout_report_path(chapter_id)
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            console.print(f"[green]✓ Chapter {chapter_id}: Report saved[/green]")
            success_map[chapter_id] = True
        except Exception as e:
            console.print(f"[red]✗ Chapter {chapter_id}: Failed to save - {e}[/red]")
            success_map[chapter_id] = False

    # Summary
    successful = sum(1 for v in success_map.values() if v)
    console.print(f"\n[bold]Scout Report Summary:[/bold]")
    console.print(f"  ✓ Successful: {successful}/{len(chapter_ids)}")
    console.print(f"  ✗ Failed: {len(chapter_ids) - successful}/{len(chapter_ids)}")

    return success_map


def get_scout_report(project_paths: ProjectPaths, chapter_id: int) -> Optional[Dict[str, Any]]:
    """
    Load an existing scout report for a chapter.

    Args:
        project_paths: Project paths configuration
        chapter_id: Chapter identifier (integer)

    Returns:
        Scout report data or None if not found
    """
    report_path = project_paths.get_scout_report_path(chapter_id)

    if not report_path.exists():
        return None

    with open(report_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def list_chapters_with_reports(project_paths: ProjectPaths) -> List[int]:
    """
    Get a list of all chapter IDs that have scout reports.

    Args:
        project_paths: Project paths configuration

    Returns:
        List of chapter IDs (integers)
    """
    chapter_ids = []
    for report_file in sorted(project_paths.scout_reports.glob("scout_report_*.json")):
        # Extract chapter ID from filename: scout_report_0001.json -> 1
        chapter_id = int(report_file.stem.split('_')[-1])
        chapter_ids.append(chapter_id)

    return chapter_ids


def list_chapters_without_reports(project_paths: ProjectPaths) -> List[int]:
    """
    Get a list of all chapter IDs that don't have scout reports yet.

    Args:
        project_paths: Project paths configuration

    Returns:
        List of chapter IDs missing reports
    """
    # Get all normalized chapters
    all_chapters = []
    for chapter_file in sorted(project_paths.normalized_html.glob("chapter_*.html")):
        chapter_id = int(chapter_file.stem.split('_')[1])
        all_chapters.append(chapter_id)

    # Get chapters with reports
    with_reports = set(list_chapters_with_reports(project_paths))

    # Return difference
    return [ch for ch in all_chapters if ch not in with_reports]


async def regenerate_scout_report(
    project_paths: ProjectPaths,
    chapter_id: int
) -> bool:
    """
    Regenerate a single scout report, overwriting any existing one.

    Args:
        project_paths: Project paths configuration
        chapter_id: Chapter identifier (integer)

    Returns:
        True if successful, False otherwise
    """
    console.print(f"[cyan]Regenerating scout report for chapter {chapter_id}...[/cyan]")

    results = await generate_scout_reports(
        project_paths,
        [chapter_id],
        force_regenerate=True
    )

    return results.get(chapter_id, False)


# CLI entry point (called from warmup command)
async def scout_warmup(
    project_paths: ProjectPaths,
    from_chapter: int,
    to_chapter: int,
    force: bool = False
) -> None:
    """
    Generate scout reports for a range of chapters.

    This is the main entry point called by the 'lw warmup' CLI command.

    Args:
        project_paths: Project paths configuration
        from_chapter: Starting chapter number (inclusive)
        to_chapter: Ending chapter number (inclusive)
        force: If True, regenerate existing reports
    """
    console.print("\n[bold cyan]═══ Scout Report Generator ═══[/bold cyan]\n")

    # Generate chapter ID list
    chapter_ids = list(range(from_chapter, to_chapter + 1))

    console.print(f"[bold]Target:[/bold] Chapters {from_chapter} to {to_chapter}")
    console.print(f"[bold]Mode:[/bold] {'Force regenerate' if force else 'Skip existing'}")
    console.print(f"[bold]Provider:[/bold] Anthropic Batch API ({SCOUT_MODEL_NAME})")

    # Generate reports
    await generate_scout_reports(
        project_paths,
        chapter_ids,
        force_regenerate=force
    )

    console.print("\n[bold cyan]═══ Scout Complete ═══[/bold cyan]\n")
