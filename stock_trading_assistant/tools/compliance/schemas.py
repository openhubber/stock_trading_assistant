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

"""Structured output for finance compliance review."""

from pydantic import BaseModel, Field


class ComplianceViolation(BaseModel):
    """A single policy mismatch between the report and an ingested rule."""

    rule_id: str = Field(description="Identifier of the policy rule, e.g. SEC-5.2")
    issue: str = Field(description="Short description of the compliance gap")
    evidence: str = Field(description="Quote or paraphrase from the report supporting the finding")
    suggestion: str = Field(description="Concrete remediation aligned with the cited policy")


class ComplianceCheckResult(BaseModel):
    """Result of comparing the advisory report against retrieved policy excerpts."""

    compliant: bool = Field(
        description="True if no material violations were found against retrieved policies"
    )
    violations: list[ComplianceViolation] = Field(
        default_factory=list,
        description="List of violations; empty when compliant is true",
    )
