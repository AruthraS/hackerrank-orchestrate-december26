
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATASET_DIR = ROOT_DIR / "dataset"


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=CODE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API credentials
    google_api_key: str = ""
    openai_api_key: str = ""

    # Models
    reasoning_provider: Literal["google", "openai"] = "google"
    reasoning_model: str = "gemini-2.5-flash"
    vision_model: str = "gemini-2.5-flash"

    # Execution
    max_concurrent_requests: int = Field(default=5, ge=1)
    max_retries: int = Field(default=3, ge=0)
    max_evaluation_retries: int = Field(default=2, ge=0)
    log_level: str = "INFO"

    # Dataset paths
    dataset_dir: Path = DATASET_DIR

    @property
    def requests_path(self) -> Path:
        return self.dataset_dir / "marketing_requests.csv"

    @property
    def sample_requests_path(self) -> Path:
        return self.dataset_dir / "sample_marketing_requests.csv"

    @property
    def sample_output_path(self) -> Path:
        return self.dataset_dir / "sample_output.csv"

    @property
    def briefs_dir(self) -> Path:
        return self.dataset_dir / "campaign_briefs"

    @property
    def media_dir(self) -> Path:
        return self.dataset_dir / "media"

    @property
    def output_path(self) -> Path:
        return ROOT_DIR / "output.csv"

    @property
    def cache_dir(self) -> Path:
        return CODE_DIR / ".cache"

    @property
    def traces_dir(self) -> Path:
        return CODE_DIR / "traces"

    @property
    def evaluation_dir(self) -> Path:
        return CODE_DIR / "evaluation"


settings = Settings()
