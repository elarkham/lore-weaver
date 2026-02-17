# src/loreweaver/cli.py
import asyncio
import shutil
import time
from pathlib import Path
from typing import List, Tuple, Optional

import typer
from rich import print
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn
from rich.prompt import Confirm

from .config import ProjectConfig, load_project_config
from .context_gen import generate_context
from .loremaster import build_knowledge_base
from .normalizer import normalize_html_file
from .paths import ProjectPaths
from .scout import scout_warmup
from .translator import (
    translate_chapter,
    generate_translation_prompt,
    submit_batch_translation,
    monitor_batch,
    get_batch_status
)

# --- Constants ---
SCOUT_CONCURRENCY_LIMIT = 10

app = typer.Typer(
    help="LoreWeaver: A context-aware narrative translation pipeline.",
    rich_markup_mode="markdown"
)

# --- Helper Functions ---

def _load_configs(novel_dir: Path) -> Tuple[ProjectPaths, ProjectConfig]:
    """Helper to load project paths and config, with validation."""
    if not novel_dir.is_dir():
        print(f"[bold red]Error:[/] Project directory not found at: {novel_dir}")
        raise typer.Exit(code=1)

    project_paths = ProjectPaths(novel_dir)

    try:
        project_config = load_project_config(novel_dir)
    except Exception as e:
        print(f"[bold red]Could not load project config: {e}[/bold red]")
        raise typer.Exit(code=1)

    print(f"Source language set to: [bold blue]{project_config.source_language}[/bold blue]")
    return project_paths, project_config

def _ensure_normalized_html(project_paths: ProjectPaths, chapter_id: int):
    """(Pull) Ensures the normalized HTML file for a chapter exists."""
    normalized_path = project_paths.get_normalized_html_path(chapter_id)
    if not normalized_path.exists():
        source_path = project_paths.get_source_html_path(chapter_id)
        if not source_path.exists():
            raise FileNotFoundError(f"Source HTML file missing for chapter {chapter_id}")
        normalize_html_file(source_path, normalized_path)

def _ensure_scout_report_sync(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """(Pull & Sync) Ensures the scout report for a chapter exists."""
    if project_paths.get_scout_report_path(chapter_id).exists():
        return
    _ensure_normalized_html(project_paths, chapter_id)
    print(f"  [dim]Generating missing scout report for Chapter {chapter_id} (sync)...[/dim]")

    # Use the async function but run it synchronously for single chapter
    from .scout import generate_scout_reports
    asyncio.run(generate_scout_reports(project_paths, [chapter_id], force_regenerate=True))

def _ensure_kb(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """(Pull) Ensures the knowledge base and lore map for a chapter exists."""
    if project_paths.get_kb_path(chapter_id).exists() and project_paths.get_lore_map_path(chapter_id).exists():
        return

    # This chapter's KB needs the previous chapter's KB. This creates the sequential chain.
    # But only if the previous chapter actually exists!
    prev_chapter_id = chapter_id - 1
    prev_source_path = project_paths.get_source_html_path(prev_chapter_id)

    if prev_source_path.exists():
        _ensure_kb(project_paths, prev_chapter_id, project_config)

    _ensure_scout_report_sync(project_paths, chapter_id, project_config)
    build_knowledge_base(project_paths, chapter_id, project_config)


def _ensure_context(project_paths: ProjectPaths, chapter_id: int, project_config: ProjectConfig):
    """(Pull) Ensures the context file for a chapter exists."""
    if project_paths.get_context_path(chapter_id).exists():
        return
    _ensure_kb(project_paths, chapter_id, project_config)
    # Fix: swap the order of chapter_id and project_config
    generate_context(project_paths, chapter_id, project_config)  # Was: (project_paths, project_config, chapter_id)

# Replace _run_parallel_scout_generation with this simpler version:
async def _run_parallel_scout_generation(
    project_paths: ProjectPaths,
    project_config: ProjectConfig,
    chapters_to_scout: List[int]
):
    """Runs scout report generation in parallel for a given list of chapters."""
    if not chapters_to_scout:
        print("✅ All necessary scout reports already exist.")
        return

    # Ensure all chapters are normalized first
    for chapter_id in chapters_to_scout:
        _ensure_normalized_html(project_paths, chapter_id)

    print("\n--- Phase 1: Scout Analysis (Parallel) ---")

    # Use the new batch scout function
    from .scout import generate_scout_reports_batch
    results = await generate_scout_reports_batch(
        project_paths,
        chapters_to_scout,
        project_config
    )

    # Check for failures
    failed = [ch_id for ch_id, status in results.items() if status == "failed"]
    if failed:
        print(f"[yellow]Warning: {len(failed)} chapters failed scout analysis: {failed}[/yellow]")

# --- CLI Commands ---

@app.command()
def warmup(
    novel_dir: Path,
    from_chapter: int = typer.Option(0, "--from", "-f", help="The starting chapter for warmup."),
    to_chapter: int = typer.Option(..., "--to", "-t", help="The ending chapter for warmup (inclusive).")
):
    """Run the analytical pipeline, parallelizing scout reports where possible."""
    project_paths, project_config = _load_configs(novel_dir)

    # Ensure all chapters are normalized first
    print(f"🔍 Normalizing chapters {from_chapter} to {to_chapter}...")
    for chapter_id in range(from_chapter, to_chapter + 1):
        _ensure_normalized_html(project_paths, chapter_id)

    # Run scout warmup (handles progress display internally)
    asyncio.run(scout_warmup(project_paths, from_chapter, to_chapter, force=False))

    # Run the sequential phase using the pull-based dependency checks
    print("\n--- Phase 2: Sequential KB & Context Build ---")
    with Progress(TextColumn("{task.description}")) as progress:
        task = progress.add_task("Building knowledge...", total=(to_chapter - from_chapter + 1))
        for chapter_id in range(from_chapter, to_chapter + 1):
            progress.update(task, description=f"Verifying Chapter {chapter_id}...", advance=0)
            try:
                _ensure_context(project_paths, chapter_id, project_config)
                progress.update(task, advance=1)
            except Exception as e:
                progress.stop()
                print(f"\n[bold red]Error on chapter {chapter_id}:[/] {e}")
                raise e

    print("\n[bold green]🔥 LoreWeaver warmup finished! Knowledge Base is up to date. ✨[/bold green]")


@app.command()
def process(
    novel_dir: Path,
    from_chapter: int = typer.Option(0, "--from", "-f"),
    to_chapter: int = typer.Option(..., "--to", "-t"),
    no_monitor: bool = typer.Option(False, "--no-monitor", help="Don't monitor batch progress after submission")
):
    """Run the FULL pipeline with batch translation."""
    # First, run the warmup logic to get all analytics done.
    warmup(novel_dir, from_chapter, to_chapter)

    # Then, submit batch translation
    project_paths, project_config = _load_configs(novel_dir)
    print("\n--- Phase 3: Batch Translation ---")

    # Collect chapters that need translation
    chapters_to_translate = []
    for ch_id in range(from_chapter, to_chapter + 1):
        if not project_paths.get_translated_html_path(ch_id).exists():
            chapters_to_translate.append(ch_id)

    if not chapters_to_translate:
        print("✅ All chapters already translated. Nothing to do.")
        return

    print(f"📦 Preparing batch translation for {len(chapters_to_translate)} chapters...")

    # Estimate cost (rough estimate: ~$0.75 per chapter)
    estimated_cost = len(chapters_to_translate) * 0.06
    print(f"💰 Estimated cost: [yellow]${estimated_cost:.2f}[/yellow] (with batch discount)")

    if not Confirm.ask("Proceed with batch submission?"):
        print("Batch submission cancelled.")
        return

    try:
        # Submit the batch
        batch_id = submit_batch_translation(project_paths, project_config, chapters_to_translate)
        print(f"\n✅ Batch submitted successfully! ID: [cyan]{batch_id}[/cyan]")

        if not no_monitor:
            print("\n📊 Starting batch monitor (Ctrl+C to stop monitoring)...")
            print("[dim]The batch will continue processing even if you stop monitoring.[/dim]\n")
            time.sleep(2)  # Give user time to read the message

            try:
                # Monitor the batch until complete or interrupted
                monitor_batch(project_paths, wait=True, poll_interval=60)
                print("\n[bold green]🎉 LoreWeaver full pipeline finished! ✨[/bold green]")
            except KeyboardInterrupt:
                print("\n\n[yellow]Monitoring stopped. Batch continues processing in background.[/yellow]")
                print(f"Run '[cyan]loreweaver batch-monitor {novel_dir}[/cyan]' to resume monitoring.")
        else:
            print(f"\nBatch processing in background. Run '[cyan]loreweaver batch-monitor {novel_dir}[/cyan]' to check progress.")

    except Exception as e:
        print(f"\n[bold red]Error during batch submission:[/] {e}")
        raise typer.Exit(code=1)

@app.command()
def batch_monitor(
    novel_dir: Path,
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait for batch completion or just show status")
):
    """Monitor the progress of the current batch translation."""
    project_paths, _ = _load_configs(novel_dir)

    try:
        if wait:
            print("📊 Monitoring batch progress (Ctrl+C to stop)...")
            print("[dim]The batch will continue processing even if you stop monitoring.[/dim]\n")
            monitor_batch(project_paths, wait=True, poll_interval=60)
            print("\n✅ Batch completed successfully!")
        else:
            # Just show current status
            status = get_batch_status(project_paths)
            if status:
                print(f"Batch ID: [cyan]{status['batch_id']}[/cyan]")
                print(f"Status: [yellow]{status['status']}[/yellow]")
                print(f"Progress: {status['completed_count']}/{status['total_count']} chapters")
                if status['failed_chapters']:
                    print(f"Failed chapters: {status['failed_chapters']}")
            else:
                print("No active batch found.")
    except KeyboardInterrupt:
        print("\n\n[yellow]Monitoring stopped. Batch continues processing in background.[/yellow]")
    except Exception as e:
        print(f"[bold red]Error monitoring batch:[/] {e}")

@app.command()
def prompt(
    novel_dir: Path,
    chapter_id: int,
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file for the prompt")
):
    """Generate the translation prompt for a chapter (for testing in web chat)."""
    project_paths, project_config = _load_configs(novel_dir)

    print(f"📝 Generating translation prompt for chapter {chapter_id}...")

    try:
        # Ensure all dependencies exist
        _ensure_context(project_paths, chapter_id, project_config)

        # Generate the prompt
        prompt_text = generate_translation_prompt(project_paths, project_config, chapter_id)

        if output:
            output.write_text(prompt_text, encoding='utf-8')
            print(f"✅ Prompt saved to [green]{output}[/green]")
        else:
            print("\n" + "="*80)
            print(prompt_text)
            print("="*80 + "\n")

    except Exception as e:
        print(f"[bold red]Error generating prompt:[/] {e}")
        raise typer.Exit(code=1)

@app.command()
def normalize(novel_dir: Path, chapter_id: int):
    """Manually run only the HTML normalizer for a single chapter."""
    project_paths, _ = _load_configs(novel_dir)
    try:
        normalize_html_file(
            project_paths.get_source_html_path(chapter_id),
            project_paths.get_normalized_html_path(chapter_id)
        )
    except Exception as e:
        print(f"[bold red]Error:[/] {e}")

@app.command()
def scout(novel_dir: Path, chapter_id: int):
    """Manually run only the Scout module for a single chapter."""
    print(f"🏃 Running Scout for chapter {chapter_id}...")
    project_paths, project_config = _load_configs(novel_dir)
    try:
        _ensure_normalized_html(project_paths, chapter_id)

        # Use the async function
        from .scout import generate_scout_reports
        results = asyncio.run(generate_scout_reports(
            project_paths,
            [chapter_id],
            force_regenerate=True
        ))

        if results.get(chapter_id):
            print("[bold green]Scout report generated successfully.[/bold green]")
        else:
            print("[bold red]Scout report generation failed.[/bold red]")
            raise typer.Exit(code=1)
    except Exception as e:
        print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(code=1)

@app.command()
def loremaster(novel_dir: Path, chapter_id: int):
    """Manually run only the LoreMaster module for a single chapter."""
    print(f"📚 Running LoreMaster for chapter {chapter_id}...")
    project_paths, project_config = _load_configs(novel_dir)
    try:
        _ensure_scout_report_sync(project_paths, chapter_id, project_config)
        build_knowledge_base(project_paths, chapter_id, project_config)
        print("[bold green]Knowledge Base built successfully.[/bold green]")
    except Exception as e:
        print(f"[bold red]Error:[/] {e}")

@app.command()
def contextgen(novel_dir: Path, chapter_id: int):
    """Manually run only the Context Generator for a single chapter."""
    print(f"🧠 Running Context Generator for chapter {chapter_id}...")
    project_paths, project_config = _load_configs(novel_dir)
    try:
        _ensure_kb(project_paths, chapter_id, project_config)
        # Fix: swap the order here too
        generate_context(project_paths, chapter_id, project_config)  # Was: (project_paths, project_config, chapter_id)
        print("[bold green]Context file generated successfully.[/bold green]")
    except Exception as e:
        print(f"[bold red]Error:[/] {e}")


@app.command()
def translate(novel_dir: Path, chapter_id: int):
    """Manually translate a single chapter (for testing, uses direct API)."""
    print(f"🌐 Running single chapter translation for chapter {chapter_id}...")
    print("[dim]Note: This uses the direct API, not batch. Use 'process' for batch translation.[/dim]")

    project_paths, project_config = _load_configs(novel_dir)
    try:
        _ensure_context(project_paths, chapter_id, project_config)
        translate_chapter(project_paths, chapter_id, project_config)
        print("[bold green]Chapter translated successfully.[/bold green]")
    except Exception as e:
        print(f"[bold red]Error:[/] {e}")

@app.command()
def sanitize_scout(
    novel_dir: Path,
    chapter_id: int,
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output file for the sanitized report"),
    show_diff: bool = typer.Option(False, "--diff", help="Show detailed differences")
):
    """Debug command to test scout report sanitization."""
    project_paths, project_config = _load_configs(novel_dir)

    print(f"🧹 Sanitizing scout report for chapter {chapter_id}...")

    scout_report_path = project_paths.get_scout_report_path(chapter_id)
    if not scout_report_path.exists():
        print(f"[bold red]Error:[/] Scout report not found for chapter {chapter_id}")
        raise typer.Exit(code=1)

    try:
        import json
        from .language_helpers import get_language_helper
        from .scout_sanitizer import ScoutReportSanitizer

        # Load raw report
        with open(scout_report_path, 'r', encoding='utf-8') as f:
            raw_report = json.load(f)

        # Get language helper
        lang_helper = get_language_helper(project_config.source_language)

        # Create sanitizer and run
        sanitizer = ScoutReportSanitizer(lang_helper)

        print("\n[bold]Sanitization Process:[/bold]")
        sanitized_report = sanitizer.sanitize(raw_report, verbose=True)

        # Helper to extract translation string from observation
        def get_translation_string(obs):
            """Extract the main translation string from an observation."""
            trans = obs.get('translation')
            if trans is None:
                return None
            if isinstance(trans, dict):
                return trans.get('name')
            return str(trans)

        # Helper to get translation components
        def get_translation_components(obs):
            """Get family and given name translations if available."""
            trans = obs.get('translation')
            if not isinstance(trans, dict):
                return None, None
            return trans.get('family_name'), trans.get('given_name')

        # Get statistics
        stats = sanitizer.get_stats(raw_report, sanitized_report)

        print("\n[bold]Sanitization Summary:[/bold]")
        print(f"  • Observations removed: {stats['observations_removed']}")
        print(f"  • Family names extracted: {stats['family_names_created']}")
        print(f"  • Pronouns filtered: {stats['pronouns_removed']}")
        print(f"  • Low confidence removed: {stats['low_confidence_removed']}")
        print(f"  • Reclassified to ROLE: {stats['reclassified_to_role']}")
        print(f"  • Entities reclassified to location: {stats['entities_reclassified_to_location']}")

        if show_diff:
            print("\n[bold]Detailed Changes:[/bold]")

            # Build observation maps for comparison
            orig_obs_map = {}
            for obs in raw_report.get('identity_observations', []):
                key = (obs.get('name'), obs.get('mention_type'), obs.get('p_id'))
                orig_obs_map[key] = obs

            san_obs_map = {}
            for obs in sanitized_report.get('identity_observations', []):
                key = (obs.get('name'), obs.get('mention_type'), obs.get('p_id'))
                san_obs_map[key] = obs

            # Show removed observations
            removed = set(orig_obs_map.keys()) - set(san_obs_map.keys())
            if removed:
                print("\n  [red]Removed observations:[/red]")
                for key in sorted(removed):
                    orig_obs = orig_obs_map[key]
                    trans = get_translation_string(orig_obs)
                    name, mention_type, p_id = key
                    if trans:
                        print(f"    - {name} → \"{trans}\" ({mention_type}, {p_id})")
                    else:
                        print(f"    - {name} ({mention_type}, {p_id})")

            # Show added FAMILY_NAME observations
            family_names = [obs for obs in sanitized_report.get('identity_observations', [])
                           if obs.get('mention_type') == 'FAMILY_NAME']
            if family_names:
                print("\n  [green]Added FAMILY_NAME observations:[/green]")
                for obs in family_names:
                    trans = get_translation_string(obs)
                    name = obs.get('name')
                    if trans:
                        print(f"    + {name} → \"{trans}\" (entity: {obs.get('local_id')}, {obs.get('p_id')})")
                    else:
                        print(f"    + {name} (entity: {obs.get('local_id')}, {obs.get('p_id')})")

            # Show reclassifications
            reclassified = []
            for san_obs in sanitized_report.get('identity_observations', []):
                name = san_obs.get('name')
                p_id = san_obs.get('p_id')
                # Find matching observation in original
                for orig_obs in raw_report.get('identity_observations', []):
                    if (orig_obs.get('name') == name and
                        orig_obs.get('p_id') == p_id and
                        orig_obs.get('mention_type') != san_obs.get('mention_type')):
                        trans = get_translation_string(san_obs)
                        reclassified.append((
                            name,
                            orig_obs.get('mention_type'),
                            san_obs.get('mention_type'),
                            trans,
                            p_id
                        ))
                        break

            if reclassified:
                print("\n  [yellow]Reclassified observations:[/yellow]")
                seen = set()
                for name, old_type, new_type, trans, p_id in reclassified:
                    key = (name, old_type, new_type)
                    if key not in seen:
                        seen.add(key)
                        if trans:
                            print(f"    ~ {name} → \"{trans}\": {old_type} → {new_type}")
                        else:
                            print(f"    ~ {name}: {old_type} → {new_type}")

        # Output the sanitized report
        if output:
            with open(output, 'w', encoding='utf-8') as f:
                json.dump(sanitized_report, f, ensure_ascii=False, indent=2)
            print(f"\n✅ Sanitized report saved to [green]{output}[/green]")

        # Always show full preview
        print("\n[bold]═══ SANITIZED REPORT - FULL PREVIEW ═══[/bold]")

        # Group observations by mention type
        obs_by_type = {}
        for obs in sanitized_report.get('identity_observations', []):
            mention_type = obs.get('mention_type', 'UNKNOWN')
            if mention_type not in obs_by_type:
                obs_by_type[mention_type] = []
            obs_by_type[mention_type].append(obs)

        # Display each type
        print("\n[bold]Identity Observations:[/bold]")
        for mention_type in ['PROPER_NAME', 'FAMILY_NAME', 'ALIAS', 'ROLE']:
            if mention_type in obs_by_type:
                observations = obs_by_type[mention_type]
                print(f"\n  [bold cyan]{mention_type}[/bold cyan] ({len(observations)} observations):")

                for obs in observations:
                    name = obs.get('name', '')
                    local_id = obs.get('local_id', '')
                    p_id = obs.get('p_id', '')

                    # Get main translation
                    trans = get_translation_string(obs)
                    trans_family, trans_given = get_translation_components(obs)

                    # Build the display string
                    display = f"    • {name}"
                    if trans:
                        display += f" → \"{trans}\""

                    display += f" [id:{local_id}, {p_id}]"

                    # Add name components if present
                    components = []
                    if obs.get('family_name'):
                        comp = f"family={obs['family_name']}"
                        if trans_family:
                            comp += f"→\"{trans_family}\""
                        components.append(comp)
                    if obs.get('given_name'):
                        comp = f"given={obs['given_name']}"
                        if trans_given:
                            comp += f"→\"{trans_given}\""
                        components.append(comp)
                    if obs.get('honorific'):
                        components.append(f"honorific={obs['honorific']}")
                    if obs.get('title'):
                        components.append(f"title={obs['title']}")

                    if components:
                        display += f"\n        Components: {', '.join(components)}"

                    print(display)

        # Show local entities with all their names
        print("\n[bold]Local Entities:[/bold]")
        entities_by_type = {}
        for entity in sanitized_report.get('local_entities', []):
            entity_type = entity.get('entity_type', 'unknown')
            if entity_type not in entities_by_type:
                entities_by_type[entity_type] = []
            entities_by_type[entity_type].append(entity)

        # Build entity-to-names mapping
        entity_names = {}
        for obs in sanitized_report.get('identity_observations', []):
            local_id = obs.get('local_id')
            if local_id not in entity_names:
                entity_names[local_id] = []

            trans = get_translation_string(obs)
            entity_names[local_id].append({
                'name': obs.get('name'),
                'translation': trans,
                'mention_type': obs.get('mention_type')
            })

        for entity_type, entities in sorted(entities_by_type.items()):
            print(f"\n  [cyan]{entity_type}[/cyan] ({len(entities)} entities):")
            for entity in entities:
                local_id = entity.get('local_id')
                names_data = entity_names.get(local_id, [])

                print(f"    • Entity {local_id}:")
                if names_data:
                    for name_info in names_data:
                        name_display = f"        - {name_info['name']}"
                        if name_info['translation']:
                            name_display += f" → \"{name_info['translation']}\""
                        name_display += f" ({name_info['mention_type']})"
                        print(name_display)
                else:
                    print(f"        [no names found]")

        # Show paragraph insights
        insights_with_entities = [pi for pi in sanitized_report.get('paragraph_insights', [])
                                  if any([pi.get('subject_entity_id'),
                                         pi.get('pov_entity_id'),
                                         pi.get('speaker_entity_id')])]

        if insights_with_entities:
            print(f"\n[bold]Paragraph Insights:[/bold] ({len(insights_with_entities)} paragraphs with entities)")
            for insight in insights_with_entities[:20]:  # Show first 20
                parts = []
                if insight.get('subject_entity_id'):
                    parts.append(f"subject={insight['subject_entity_id']}")
                if insight.get('pov_entity_id'):
                    parts.append(f"pov={insight['pov_entity_id']}")
                if insight.get('speaker_entity_id'):
                    parts.append(f"speaker={insight['speaker_entity_id']}")
                print(f"    • {insight['p_id']}: {', '.join(parts)}")

            if len(insights_with_entities) > 20:
                print(f"    ... and {len(insights_with_entities) - 20} more paragraphs")

        # Show glossary terms
        glossary = sanitized_report.get('glossary_terms', [])
        if glossary:
            print(f"\n[bold]Glossary Terms:[/bold] ({len(glossary)} terms)")
            for term in glossary[:30]:  # Show first 30
                trans = term.get('translation', '')
                term_display = f"    • {term['term_value']}"
                if trans:
                    term_display += f" → \"{trans}\""
                term_display += f" ({term.get('p_id')})"
                print(term_display)

            if len(glossary) > 30:
                print(f"    ... and {len(glossary) - 30} more terms")

        # Show attribute observations
        attributes = sanitized_report.get('attribute_observations', [])
        if attributes:
            print(f"\n[bold]Attribute Observations:[/bold] ({len(attributes)} attributes)")
            for attr in attributes[:20]:  # Show first 20
                print(f"    • {attr['local_id']}: {attr['name']}={attr['value']} ({attr.get('p_id')})")

            if len(attributes) > 20:
                print(f"    ... and {len(attributes) - 20} more attributes")

    except Exception as e:
        print(f"[bold red]Error during sanitization:[/] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command()
def reset(novel_dir: Path):
    """Deletes all generated files, leaving only source_html."""
    print(f"[bold yellow]⚠️ WARNING: This is a destructive operation.[/bold yellow]")
    project_paths = ProjectPaths(novel_dir)
    dirs_to_reset = [
        project_paths.knowledge_base,
        project_paths.lore_maps,
        project_paths.contexts,
        project_paths.batch_state,
    ]
    print("This will delete the contents of the following directories:")
    for d in dirs_to_reset:
        print(f"  - [cyan]{d}[/cyan]")

    confirmed = Confirm.ask("Are you sure you want to proceed?")
    if not confirmed:
        print("Reset operation cancelled.")
        raise typer.Abort()

    print("\nProceeding with reset...")
    for d in dirs_to_reset:
        try:
            if d.exists():
                print(f"  🔥 Deleting contents of [cyan]{d.name}[/]...")
                shutil.rmtree(d)
                d.mkdir()
        except Exception as e:
            print(f"  [bold red]Error removing {d}:[/] {e}")

    print("\n[bold green]✅ Project reset complete.[/bold green]")

if __name__ == "__main__":
    app()
