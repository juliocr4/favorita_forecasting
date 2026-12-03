from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]

class GeneralSettings(BaseSettings):
    models_obj_path: str | Path
    sample_size: int | float
    api_url: str

    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / ".env.local"),  # later files override earlier ones
        env_prefix="GL_",
        extra="ignore",
    )

@lru_cache
def get_gl_config() -> GeneralSettings:
    return GeneralSettings()