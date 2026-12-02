"""Multigrain infra errors."""

from __future__ import annotations

from multigrain.infra.files import redact


class RetryLater(Exception):
    pass


class ConfigFailure(Exception):
    def __init__(self, message):
        super().__init__(redact(str(message)))


class ContextFailure(ConfigFailure):
    pass
