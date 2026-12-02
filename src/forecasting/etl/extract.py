from pathlib import Path
import kagglehub
from pydantic import ValidationError
import os
from logging import Logger

from forecasting.configuration import get_kaggle_auth, get_dl_paths

def login_kaggle(log: Logger = Logger) -> None:
    log.info("Reading kaggle's api's credentials")
    try:
        auth = get_kaggle_auth()  # env vars first, then .env / .env.local
        log.info("Kaggle's api's credentials loaded")
        os.environ["KAGGLE_API_TOKEN"] = auth.api_token
    except ValidationError as e:
        log.error("Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY "
            f"as environment variables or in {{project_root}}/.env.local."
                  f"Message: {e}")
        raise

def get_kaggle_data(
        competition: str = 'store-sales-time-series-forecasting',
        output_dir: str | Path | None = None,
        log: Logger = Logger):

    log.info("Logging into kaggle")
    login_kaggle(log = log)

    if output_dir is not None:
        log.info(f"Creating output_dir={output_dir}")
        try:
            output_dir = Path(output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            log.info("output_dir created.")
        except FileExistsError:
            # Raised even with exist_ok=True if a regular FILE already has this exact name
            log.error(f"Cannot create directory: A file already exists at '{output_dir}'.")
            raise
        except NotADirectoryError:
            # Raised on Linux/macOS if a parent segment in the path is a file, not a folder
            log.error(f"Invalid path: A parent component in '{output_dir}' is a file.")
            raise
        except PermissionError:
            # Raised if your script lacks write permissions
            log.error(f"Permission denied: Cannot create '{output_dir}'.")
            raise
        except OSError as exc:
            # Fallback for other OS issues (e.g., invalid drive letter, disk full, read-only filesystem)
            log.error(f"OS error creating directory '{output_dir}': {exc}")
            raise

    # TODO: Falta error handling
    log.info("Getting data.")
    kagglehub.competition_download(
        handle=competition,
        output_dir=str(output_dir) if output_dir else None,
        force_download=True
    )