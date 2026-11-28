from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class KaggleAuth(BaseSettings):
    api_token: str

    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / ".env.local"),  # later files override earlier ones
        env_prefix="KAGGLE_",
        extra="ignore",
    )


@lru_cache
def get_kaggle_auth() -> KaggleAuth:
    return KaggleAuth()