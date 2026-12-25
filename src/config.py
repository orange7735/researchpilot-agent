from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings for ResearchPilot."""

    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    tavily_api_key: str
    max_concurrent_researchers: int
    output_dir: Path


def get_settings() -> Settings:
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        max_concurrent_researchers=int(os.getenv("MAX_CONCURRENT_RESEARCHERS", "3")),
        output_dir=BASE_DIR / "output",
    )
