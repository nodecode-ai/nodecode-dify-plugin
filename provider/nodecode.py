"""Nodecode Dify model provider."""

from __future__ import annotations

from dify_plugin import ModelProvider

from models.client import validate_access


class NodecodeModelProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: dict) -> None:
        validate_access(credentials)
