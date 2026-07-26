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

"""Shared Google Cloud / Vertex AI configuration helpers for the scripts."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class GcpSettings:
    """Resolved Vertex AI project/location/bucket triple."""

    project_id: str | None
    location: str | None
    bucket: str | None


def resolve_gcp_settings(
    project_id: str | None = None,
    location: str | None = None,
    bucket: str | None = None,
) -> GcpSettings:
    """Resolve GCP settings from explicit args, falling back to env vars."""
    return GcpSettings(
        project_id=project_id or os.getenv("GOOGLE_CLOUD_PROJECT"),
        location=location or os.getenv("GOOGLE_CLOUD_LOCATION"),
        bucket=bucket or os.getenv("GOOGLE_CLOUD_STORAGE_BUCKET"),
    )


def init_vertexai(settings: GcpSettings) -> bool:
    """Validate ``settings`` and initialize Vertex AI.

    Prints the first missing-variable message and returns ``False`` when any
    required value is absent; otherwise calls ``vertexai.init`` and returns
    ``True``.
    """
    for name, value in (
        ("GOOGLE_CLOUD_PROJECT", settings.project_id),
        ("GOOGLE_CLOUD_LOCATION", settings.location),
        ("GOOGLE_CLOUD_STORAGE_BUCKET", settings.bucket),
    ):
        if not value:
            print(f"Missing required environment variable: {name}")
            return False

    import vertexai

    vertexai.init(
        project=settings.project_id,
        location=settings.location,
        staging_bucket=f"gs://{settings.bucket}",
    )
    return True
