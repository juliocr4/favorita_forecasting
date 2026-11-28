from pathlib import Path
import kagglehub
from pydantic import ValidationError
import os

from forecasting.configuration import get_kaggle_auth


def login_kaggle() -> None:
    try:
        auth = get_kaggle_auth()  # env vars first, then .env / .env.local
    except ValidationError as e:
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY "
            f"as environment variables or in {{project_root}}/.env.local"
        ) from e

    os.environ["KAGGLE_API_TOKEN"] = auth.api_token


def get_kaggle_data(competition: str, output_dir: str | Path | None = None) -> Path:
    login_kaggle()

    if output_dir is not None:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.competition_download(
        handle=competition,
        output_dir=str(output_dir) if output_dir else None,
    )
    return Path(path)