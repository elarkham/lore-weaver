# src/loreweaver/paths.py
from pathlib import Path

class ProjectPaths:
    """A class to manage all file paths for a given novel project."""
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir.resolve()

        self.source_html = self.base_dir / "source_html"
        self.normalized_html = self.base_dir / "normalized_html"
        self.scout_reports = self.base_dir / "scout_reports"
        self.knowledge_base = self.base_dir / "knowledge_base"
        self.lore_maps = self.base_dir / "lore_maps"
        self.contexts = self.base_dir / "contexts"
        self.translated_html = self.base_dir / "translated_html"
        self.batch_state = self.base_dir / ".batch_state"


        # Create directories if they don't exist
        for path in [self.source_html, self.normalized_html, self.scout_reports,
                     self.knowledge_base, self.lore_maps, self.contexts,
                     self.translated_html, self.batch_state]:
            path.mkdir(parents=True, exist_ok=True)

    def get_current_batch_path(self) -> Path:
      """Get the path to the current batch state file."""
      return self.batch_state / "current_batch.json"

    def _get_chapter_stem(self, chapter_id: int) -> str:
        return f"chapter_{str(chapter_id).zfill(4)}"

    def get_source_html_path(self, chapter_id: int) -> Path:
        return self.source_html / f"{self._get_chapter_stem(chapter_id)}.html"

    def get_normalized_html_path(self, chapter_id: int) -> Path:
        return self.normalized_html / f"{self._get_chapter_stem(chapter_id)}.html"

    def get_scout_report_path(self, chapter_id: int) -> Path:
        return self.scout_reports / f"scout_report_{str(chapter_id).zfill(4)}.json"

    def get_kb_path(self, chapter_id: int) -> Path:
        return self.knowledge_base / f"kb_{str(chapter_id).zfill(4)}.json"

    def get_lore_map_path(self, chapter_id: int) -> Path: # <-- NEW METHOD
        return self.lore_maps / f"lore_map_{str(chapter_id).zfill(4)}.json"

    def get_context_path(self, chapter_id: int) -> Path:
        return self.contexts / f"context_{str(chapter_id).zfill(4)}.json"

    def get_translated_html_path(self, chapter_id: int) -> Path:
        return self.translated_html / f"{self._get_chapter_stem(chapter_id)}.html"
