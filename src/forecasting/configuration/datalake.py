from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]

class DatalakeSettings(BaseSettings):
    raw: str | Path
    processed: str | Path

    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / ".env.local"),  # later files override earlier ones
        env_prefix="DL_",
        extra="ignore",
    )

@lru_cache
def get_dl_paths() -> DatalakeSettings:
    return DatalakeSettings()