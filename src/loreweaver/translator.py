# src/loreweaver/translator.py
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

import jinja2
from bs4 import BeautifulSoup
from rich import print
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn, SpinnerColumn
from anthropic import Anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from .config import app_settings, ProjectConfig
from .paths import ProjectPaths

# --- Constants & Client Setup ---
#TRANSLATOR_MODEL_NAME = "claude-sonnet-4-20250514"
TRANSLATOR_MODEL_NAME = "claude-sonnet-4-5-20250929"
PROMPT_TEMPLATE_DIR = Path(__file__).parent.parent.parent / "prompts"
STATIC_PROMPT_TEMPLATE = "translator_static.jinja2"  # Static part (cached)
DYNAMIC_PROMPT_TEMPLATE = "translator_dynamic.jinja2"  # Dynamic part (per chapter)


# Initialize Anthropic client
try:
    anthropic_client = Anthropic(api_key=app_settings.ANTHROPIC_API_KEY)
except Exception as e:
    print(f"[bold red]Error:[/] Could not initialize Anthropic client. Check ANTHROPIC_API_KEY in .env")
    anthropic_client = None

# --- Helper Functions ---

def _annotate_html(html_content: str, paragraph_hints: dict) -> str:
    """
    Injects the local_id from the context hints directly into the HTML
    as data-hint-* attributes.
    """
    if not paragraph_hints:
        return html_content

    soup = BeautifulSoup(html_content, 'html.parser')

    for p_id, hints in paragraph_hints.items():
        tag = soup.find('p', id=p_id)
        if not tag:
            continue

        for hint_type, local_id in hints.items():
            if local_id:
                tag[f'data-hint-{hint_type}'] = local_id

    return soup.decode()

def _format_entity_map_for_prompt(local_entity_map: dict) -> dict:
    """
    Formats the local entity map into a human-readable string representation
    for the prompt.
    """
    formatted_map = {}
    for local_id, data in local_entity_map.items():
        ref = data.get("canonical_ref", "Unknown")
        gender = data.get("gender")
        parts = [ref]
        if gender:
            parts.append(f"(gender: {gender})")
        formatted_map[local_id] = " ".join(parts)
    return formatted_map

def _prepare_static_prompt(project_config: ProjectConfig, project_notes: str) -> str:
    """Prepare the static (cacheable) part of the prompt."""
    lang_map = {"ko": "Korean", "ja": "Japanese"}
    source_language_name = lang_map.get(project_config.source_language, project_config.source_language)

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(PROMPT_TEMPLATE_DIR), autoescape=False)
    template = env.get_template(STATIC_PROMPT_TEMPLATE)
    return template.render(
        source_language_name=source_language_name,
        project_notes=project_notes
    )

def _prepare_dynamic_prompt(
    annotated_html: str,
    glossary: dict,
    local_entity_map: dict
) -> str:
    """Prepare the dynamic (per-chapter) part of the prompt."""
    glossary_rules = [f"'{source}': '{translation}'" for source, translation in glossary.items()]
    formatted_entity_map = _format_entity_map_for_prompt(local_entity_map)

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(PROMPT_TEMPLATE_DIR), autoescape=False)
    template = env.get_template(DYNAMIC_PROMPT_TEMPLATE)
    return template.render(
        glossary_rules=glossary_rules,
        local_entity_map=formatted_entity_map,
        annotated_html=annotated_html
    )

def _load_chapter_context(project_paths: ProjectPaths, project_config: ProjectConfig, chapter_id: int) -> Dict[str, Any]:
    """Load all necessary context for a chapter translation."""
    normalized_html_path = project_paths.get_normalized_html_path(chapter_id)
    context_path = project_paths.get_context_path(chapter_id)
    notes_path = project_paths.base_dir / "notes.txt"

    # Load source files
    with open(normalized_html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    with open(context_path, 'r', encoding='utf-8') as f:
        context_data = json.load(f)

    # Load project notes if they exist
    project_notes = ""
    if notes_path.exists():
        with open(notes_path, 'r', encoding='utf-8') as f:
            project_notes = f.read()

    # Annotate HTML
    paragraph_hints = context_data.get("paragraph_hints", {})
    annotated_html = _annotate_html(html_content, paragraph_hints)

    return {
        "annotated_html": annotated_html,
        "glossary": context_data.get("glossary", {}),
        "local_entity_map": context_data.get("entities", {}),
        "project_notes": project_notes
    }

def _estimate_output_tokens(html_content: str) -> int:
    """
    Estimate the token count of translated HTML output.
    Returns estimated token count.
    """
    # Strip data-hint attributes for accurate estimation
    soup = BeautifulSoup(html_content, 'html.parser')

    # Remove data-hint-* attributes
    for tag in soup.find_all(attrs=lambda x: x and any(k.startswith('data-hint-') for k in x.keys())):
        for attr in list(tag.attrs.keys()):
            if attr.startswith('data-hint-'):
                del tag[attr]

    # Get text content only (no HTML tags)
    text_content = soup.get_text()

    # Remove excessive whitespace
    text_content = ' '.join(text_content.split())

    # Rough estimation for CJK -> English translation:
    # - CJK characters often become ~0.7 English words
    # - 1 English word ≈ 1.3 tokens
    # - Add HTML overhead

    char_count = len(text_content)

    # Estimate English word count (CJK chars * 0.7)
    estimated_words = char_count * 0.7

    # Estimate tokens (words * 1.3)
    estimated_tokens = int(estimated_words * 1.3)

    # Add buffer for HTML structure (tags, attributes, etc.)
    # The HTML structure usually adds 300-500 tokens
    html_overhead = 500

    total_estimate = estimated_tokens + html_overhead

    return total_estimate

# --- Batch State Management ---

def _load_batch_state(project_paths: ProjectPaths) -> Optional[Dict[str, Any]]:
    """Load the current batch state if it exists."""
    batch_state_path = project_paths.get_current_batch_path()
    if batch_state_path.exists():
        with open(batch_state_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def _save_batch_state(project_paths: ProjectPaths, batch_state: Dict[str, Any]):
    """Save the batch state to disk."""
    batch_state_path = project_paths.get_current_batch_path()
    with open(batch_state_path, 'w', encoding='utf-8') as f:
        json.dump(batch_state, f, indent=2, ensure_ascii=False)

# --- Public Functions ---

def generate_translation_prompt(project_paths: ProjectPaths, project_config: ProjectConfig, chapter_id: int) -> str:
    """
    Generate the full translation prompt for a chapter (for testing in web interfaces).
    Combines both static and dynamic parts into a single string.
    """
    context = _load_chapter_context(project_paths, project_config, chapter_id)

    # Get both parts
    static_part = _prepare_static_prompt(project_config, context["project_notes"])
    dynamic_part = _prepare_dynamic_prompt(
        context["annotated_html"],
        context["glossary"],
        context["local_entity_map"]
    )

    # Combine for web testing
    return static_part + "\n" + dynamic_part

def translate_chapter(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """
    Translate a single chapter using batch API (batch of 1).
    """
    if not anthropic_client:
        raise ConnectionError("Anthropic client not initialized.")

    print(f"  🌐 Submitting chapter {chapter_id} for translation...")

    # Submit as a batch of 1 (will still use caching)
    batch_id = submit_batch_translation(project_paths, project_config, [chapter_id])

    print(f"  ⏳ Waiting for translation to complete...")
    print(f"  [dim]Batch ID: {batch_id}[/dim]")

    # Monitor until complete
    success = monitor_batch(project_paths, wait=True, poll_interval=30)

    if not success:
        raise Exception(f"Translation failed for chapter {chapter_id}")

def submit_batch_translation(
    project_paths: ProjectPaths,
    project_config: ProjectConfig,
    chapter_ids: List[int]
) -> str:
    """
    Submit a batch of chapters for translation with caching.
    Returns the batch ID.
    """
    if not anthropic_client:
        raise ConnectionError("Anthropic client not initialized.")

    print(f"  📦 Preparing {len(chapter_ids)} chapters for batch submission...")

    # Pre-validate chapter lengths
    print(f"  📏 Validating chapter lengths...")
    problem_chapters = []

    for chapter_id in chapter_ids:
        normalized_html_path = project_paths.get_normalized_html_path(chapter_id)
        with open(normalized_html_path, 'r', encoding='utf-8') as f:
            html_content = f.read()

    if problem_chapters:
        print(f"\n[bold red]Cannot proceed: {len(problem_chapters)} chapters exceed token limits[/bold red]")
        print(f"Problem chapters: {problem_chapters}")
        raise ValueError(f"Chapters too long for translation: {problem_chapters}")

    # Load project notes once (same for all chapters)
    notes_path = project_paths.base_dir / "notes.txt"
    project_notes = ""
    if notes_path.exists():
        with open(notes_path, 'r', encoding='utf-8') as f:
            project_notes = f.read()

    # Prepare the static prompt once (cached across all chapters)
    static_prompt = _prepare_static_prompt(project_config, project_notes)

    # Prepare batch requests
    requests = []
    for chapter_id in chapter_ids:
        # Load chapter-specific context
        context = _load_chapter_context(project_paths, project_config, chapter_id)

        # Generate the dynamic part for this chapter
        dynamic_prompt = _prepare_dynamic_prompt(
            context["annotated_html"],
            context["glossary"],
            context["local_entity_map"]
        )

        # Create the request with caching
        request = Request(
            custom_id=f"chapter_{chapter_id}",
            params=MessageCreateParamsNonStreaming(
                model=TRANSLATOR_MODEL_NAME,
                max_tokens=64000,
                temperature=1.0,
                system=[
                    {
                        "type": "text",
                        "text": static_prompt,
                        "cache_control": {"type": "ephemeral"}  # Cache this part
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": dynamic_prompt  # This part changes per chapter
                    }
                ]
            )
        )
        requests.append(request)

    # Submit the batch
    print(f"  📤 Submitting batch to Anthropic (with caching enabled)...")
    batch = anthropic_client.beta.messages.batches.create(requests=requests)

    # Save batch state
    batch_state = {
        "batch_id": batch.id,
        "created_at": datetime.now().isoformat(),
        "chapters": chapter_ids,
        "status": "in_progress",
        "completed_count": 0,
        "total_count": len(chapter_ids),
        "failed_chapters": [],
        "completed_chapters": []
    }
    _save_batch_state(project_paths, batch_state)

    return batch.id

def get_batch_status(project_paths: ProjectPaths) -> Optional[Dict[str, Any]]:
    """Get the current batch status without updating."""
    return _load_batch_state(project_paths)

def monitor_batch(
    project_paths: ProjectPaths,
    wait: bool = True,
    poll_interval: int = 25
) -> bool:
    """
    Monitor the progress of the current batch.
    If wait=True, blocks until completion.
    Returns True if batch completed successfully.
    """
    if not anthropic_client:
        raise ConnectionError("Anthropic client not initialized.")

    batch_state = _load_batch_state(project_paths)
    if not batch_state:
        print("[yellow]No active batch found.[/yellow]")
        return False

    batch_id = batch_state["batch_id"]
    total_chapters = batch_state["total_count"]

    if not wait:
        # Just check once and return
        batch = anthropic_client.beta.messages.batches.retrieve(batch_id)
        print(f"Batch status: [yellow]{batch.processing_status}[/yellow]")
        print(f"Progress: {batch.request_counts.succeeded}/{total_chapters} completed")
        return batch.processing_status == "ended"

    # Monitor with progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        refresh_per_second=1
    ) as progress:

        task = progress.add_task(
            f"Processing batch {batch_id[:8]}...",
            total=total_chapters
        )

        last_update = 0

        while True:
            try:
                # Get batch status from API
                batch = anthropic_client.beta.messages.batches.retrieve(batch_id)

                # Update progress
                completed = batch.request_counts.succeeded
                failed = batch.request_counts.errored

                if completed > last_update:
                    progress.update(task, completed=completed)
                    last_update = completed

                # Update batch state
                batch_state["completed_count"] = completed
                batch_state["status"] = batch.processing_status
                _save_batch_state(project_paths, batch_state)

                # Check if complete
                if batch.processing_status == "ended":
                    progress.update(task, completed=total_chapters)

                    # Retrieve and save results
                    print("\n  📥 Retrieving translation results...")
                    _retrieve_batch_results(project_paths, batch_id, batch_state)

                    return True

                elif batch.processing_status in ["failed", "expired"]:
                    print(f"\n[bold red]Batch {batch.processing_status}![/bold red]")
                    return False

                # Update description with error count if any
                if failed > 0:
                    progress.update(
                        task,
                        description=f"Processing batch {batch_id[:8]}... ({failed} errors)"
                    )

                # Wait before next poll
                time.sleep(poll_interval)

            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"\n[bold red]Error monitoring batch:[/] {e}")
                raise

def _retrieve_batch_results(project_paths: ProjectPaths, batch_id: str, batch_state: Dict[str, Any]):
    """Retrieve and save the results from a completed batch."""
    if not anthropic_client:
        raise ConnectionError("Anthropic client not initialized.")

    print(f"  📄 Fetching results for {batch_state['total_count']} chapters...")

    # Retrieve all results
    results = anthropic_client.beta.messages.batches.results(batch_id)

    success_count = 0
    error_count = 0
    error_details = []  # Track detailed error info

    for result in results:
        if result.result.type == "succeeded":
            # Extract chapter ID from custom_id
            chapter_id = int(result.custom_id.replace("chapter_", ""))

            # Get the translated content
            translated_html = result.result.message.content[0].text

            # Clean up if wrapped in code blocks
            if translated_html.strip().startswith("```html"):
                translated_html = translated_html.strip()[7:-3].strip()
            elif translated_html.strip().startswith("```"):
                translated_html = translated_html.strip()[3:-3].strip()

            # Save the translation
            output_path = project_paths.get_translated_html_path(chapter_id)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(translated_html)

            batch_state["completed_chapters"].append(chapter_id)
            success_count += 1

        else:
            # Handle error - properly access error attributes
            chapter_id = int(result.custom_id.replace("chapter_", ""))
            batch_state["failed_chapters"].append(chapter_id)
            error_count += 1

            # Extract error details properly from BetaErrorResponse
            error_obj = result.result.error

            # Try different ways to get the error message
            error_msg = "Unknown error"
            if hasattr(error_obj, 'type'):
                error_msg = f"Type: {error_obj.type}"
            if hasattr(error_obj, 'error'):
                # Sometimes the actual error is nested
                if hasattr(error_obj.error, 'message'):
                    error_msg = error_obj.error.message
                elif hasattr(error_obj.error, 'type'):
                    error_msg = f"Error type: {error_obj.error.type}"
                else:
                    error_msg = str(error_obj.error)
            elif hasattr(error_obj, '__dict__'):
                # Fall back to showing all attributes
                error_msg = f"Error details: {error_obj.__dict__}"
            else:
                # Last resort - convert to string
                error_msg = str(error_obj)

            print(f"    [red]Chapter {chapter_id} failed: {error_msg}[/red]")

            # Store detailed error info
            error_details.append({
                "chapter_id": chapter_id,
                "error": error_msg,
                "raw_error": str(error_obj)
            })

    # Save error details to a file for debugging
    if error_details:
        error_log_path = project_paths.base_dir / "batch_errors.json"
        with open(error_log_path, 'w', encoding='utf-8') as f:
            json.dump(error_details, f, indent=2, ensure_ascii=False)
        print(f"  📝 Detailed error log saved to: {error_log_path}")

    # Update final batch state
    batch_state["status"] = "completed"
    batch_state["completed_at"] = datetime.now().isoformat()
    batch_state["error_details"] = error_details  # Add error details to state
    _save_batch_state(project_paths, batch_state)

    print(f"  ✅ Retrieved {success_count} successful translations")
    if error_count > 0:
        print(f"  ⚠️ {error_count} chapters failed - check batch_errors.json for details")
        print(f"  💡 To retry failed chapters: lw batch-retry")

