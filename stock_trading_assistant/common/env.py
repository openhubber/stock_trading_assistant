# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment-variable and logging helpers shared by the services."""

from __future__ import annotations

import logging

import os

_LOG_FORMAT = "[%(levelname)s] %(message)s"


def first_env(*names: str, default: str = "") -> str:
    """Return the first non-empty (stripped) value among ``names`` env vars.

    Falls back to ``default`` when none are set. Consolidates the repeated
    "read a var, else a backward-compatible alias, else a default" pattern.
    """
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def configure_logging(level: int = logging.INFO) -> None:
    """Apply the shared ``[LEVEL] message`` logging format used by the services."""
    logging.basicConfig(format=_LOG_FORMAT, level=level)
