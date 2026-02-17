# src/loreweaver/config.py
import json
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from rich import print

# --- Global App Settings (from .env file) ---

class AppSettings(BaseSettings):
    """Loads global application settings from the .env file."""
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')
    OPENROUTER_API_KEY: str
    ANTHROPIC_API_KEY: str
    GOOGLE_API_KEY: str = Field(default="", description="Google AI Studio API key")

# Create a single instance for the application's API key
try:
    app_settings = AppSettings()
except Exception as e:
    print(f"[bold red]Error:[/] Could not load global settings from .env file.")
    print("Please ensure you have a .env file with OPENROUTER_API_KEY set.")
    exit(1)


# --- Project-Specific Settings (from config.json) ---

class ProjectConfig(BaseModel):
    """
    Defines the structure and defaults for a project's config.json file.
    """
    source_language: str = Field(..., description="The ISO 639-1 code for the source language (e.g., 'ko', 'ja').")

    glossary: dict[str, str] = Field(
        default_factory=dict,
        description="Manual translation overrides for any terms. Maps source term to desired translation."
    )

    attribute_overrides: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Attribute overrides by canonical reference. E.g., {'Haneul': {'gender': 'female'}}"
    )
    # Add any other project-specific settings here in the future
    # e.g., target_language: str = "en"

def load_project_config(novel_dir: Path) -> ProjectConfig:
    """Loads and validates the config.json for a specific novel project."""
    config_path = novel_dir / "config.json"
    if not config_path.exists():
        print(f"[bold red]Error:[/] Project configuration file not found.")
        print(f"Please create a 'config.json' file in the directory: [cyan]{novel_dir}[/cyan]")
        print(f"Example content: [dim]{{'source_language': 'ko'}}[/dim]")
        raise FileNotFoundError(f"config.json not found in {novel_dir}")

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        return ProjectConfig(**config_data)
    except Exception as e:
        print(f"[bold red]Error:[/] Failed to load or validate 'config.json'.")
        print(f"[dim]{e}[/dim]")
        raise
