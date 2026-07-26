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

"""Shared test setup.

``stock_trading_assistant/__init__.py`` calls ``google.auth.default()`` at import
time, so unit tests that only exercise local logic would otherwise require
Application Default Credentials. When ADC is unavailable, stand in anonymous
credentials so the package can be imported offline.
"""

import google.auth
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import DefaultCredentialsError

try:
    google.auth.default()
except DefaultCredentialsError:
    google.auth.default = lambda *args, **kwargs: (
        AnonymousCredentials(),
        "test-project",
    )
