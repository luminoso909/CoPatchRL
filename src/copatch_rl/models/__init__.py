"""Model adapters. Importing this package never imports ML libraries or loads weights."""

from copatch_rl.models.api_client import (
    HTTPConfig,
    HTTPRequest,
    HTTPResponse,
    OpenAICompatibleClient,
)
from copatch_rl.models.base import ModelCallError, parse_action
from copatch_rl.models.fake import FakeClient
from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient

__all__ = [
    "FakeClient",
    "HTTPConfig",
    "HTTPRequest",
    "HTTPResponse",
    "LocalConfig",
    "LocalModelClient",
    "ModelCallError",
    "OpenAICompatibleClient",
    "parse_action",
]
