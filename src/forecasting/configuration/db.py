from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

class DBAuth(BaseSettings):
    host: str = "localhost"
    name: str = "postgres"
    user: str = "postgres"
    password: str

    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / ".env.docker"),  # later files override earlier ones
        env_prefix="DB_",
        extra="ignore",
    )

@lru_cache
def get_db_auth() -> DBAuth:
    return DBAuth()