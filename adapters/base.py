"""Base adapter interface and metadata contract."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class MissingEnvVarError(RuntimeError):
    """Raised when a commercial API adapter's required env var is not set."""


@dataclass
class ModelMeta:
    id: str
    display_name: str
    family: str
    kind: str  # "open" or "commercial_stub"
    repo_or_endpoint: str
    version: str  # HF commit SHA or API model_id
    params: str
    license: str
    commercial_ok: bool
    notes: str = ""
    docs_url: str = ""
    required_env_vars: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class ASRAdapter(ABC):
    meta: ModelMeta

    def check_env(self) -> list[str]:
        return [v for v in self.meta.required_env_vars if not os.environ.get(v)]

    def load(self) -> None:
        """Load model weights or initialize client."""

    @abstractmethod
    def transcribe(self, wav_path: str) -> str:
        """Transcribe a single 16kHz mono WAV file and return raw text."""

    def close(self) -> None:
        """Optional cleanup."""
