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

"""Stock trading assistant: provide reasonable investment strategies"""

import logging
import os

import google.auth
from google.auth.exceptions import DefaultCredentialsError

from . import agent

logger = logging.getLogger(__name__)

try:
    _, project_id = google.auth.default()
except DefaultCredentialsError:
    # Importing the package must not hard-fail for local, non-Vertex use; any
    # model or embedding call will still fail loudly with its own error.
    logger.warning(
        "No Google Cloud credentials found: set GOOGLE_CLOUD_PROJECT and run "
        "`gcloud auth application-default login`. Model and embedding calls will fail."
    )
else:
    if project_id:
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)

os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")
