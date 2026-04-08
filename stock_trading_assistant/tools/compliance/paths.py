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

"""Paths for compliance policy files and the vector index."""

from pathlib import Path

# stock_trading_assistant/tools/compliance/paths.py -> package root is parents[2]
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

COMPLIANCE_DATA_DIR = _PACKAGE_ROOT / "sub_agents" / "finance_compliance" / "data"
POLICIES_DIR = COMPLIANCE_DATA_DIR / "policies"
VECTOR_INDEX_PATH = COMPLIANCE_DATA_DIR / "compliance_vector_index.json"
