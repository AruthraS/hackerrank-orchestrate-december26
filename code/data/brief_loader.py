import re
from pathlib import Path

from config import settings


class BriefLoader:

    CAMPAIGN_PATTERN = re.compile(
        r"\*\*Campaign ID\*\*\s*`(campaign_\d+)`"
    )

    def __init__(
        self,
        briefs_dir: Path = settings.briefs_dir,
    ):
        self.briefs_dir = briefs_dir
        self.index: dict[str, Path] = {}
        self.cache: dict[str, str] = {}

        self._build_index()

    def _build_index(self) -> None:

        for path in sorted(self.briefs_dir.glob("*.md")):

            content = path.read_text(encoding="utf-8")

            match = self.CAMPAIGN_PATTERN.search(content)

            if not match:
                raise ValueError(
                    f"Campaign ID missing in {path.name}"
                )

            campaign_id = match.group(1)

            if campaign_id in self.index:
                raise ValueError(
                    f"Duplicate campaign ID: {campaign_id}"
                )

            self.index[campaign_id] = path
            self.cache[campaign_id] = content

    def load(self, campaign_id: str) -> str:

        if campaign_id not in self.cache:
            raise KeyError(
                f"Unknown campaign ID: {campaign_id}"
            )

        return self.cache[campaign_id]

    def get_path(self, campaign_id: str) -> Path:

        if campaign_id not in self.index:
            raise KeyError(
                f"Unknown campaign ID: {campaign_id}"
            )

        return self.index[campaign_id]

    def list_campaigns(self) -> list[str]:
        return sorted(self.index.keys())


brief_loader = BriefLoader()
