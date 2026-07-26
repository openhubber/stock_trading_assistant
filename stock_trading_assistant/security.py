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

"""Shared HTTP security helpers (CORS + optional API-key auth) for the REST APIs."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)


def configure_cors(app: FastAPI, origins_env_var: str) -> None:
    """Attach a safely-configured CORS middleware.

    Cross-origin access is **disabled by default**: the middleware is only added
    when ``origins_env_var`` lists explicit origins (comma-separated). Credentials
    are never allowed together with a wildcard ``*`` origin, which browsers reject
    and which would otherwise expose credentialed endpoints to any site.
    """
    origins = [o.strip() for o in os.getenv(origins_env_var, "").split(",") if o.strip()]
    if not origins:
        return

    allow_wildcard = "*" in origins
    if allow_wildcard:
        logger.warning(
            "%s is set to '*' (any origin); disabling allow_credentials for safety. "
            "List explicit origins to permit credentialed cross-origin requests.",
            origins_env_var,
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=not allow_wildcard,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def require_api_key(env_var: str) -> Callable[..., Awaitable[None]]:
    """Return a FastAPI dependency enforcing an API key read from ``env_var``.

    When ``env_var`` is unset/empty, authentication is disabled (a warning is
    logged once at import) so local development keeps working. When set, requests
    must present the key via the ``X-API-Key`` header or ``Authorization: Bearer
    <key>``. Comparison is constant-time.
    """
    if not os.getenv(env_var, "").strip():
        logger.warning(
            "%s is not set: REST endpoints are UNAUTHENTICATED. Set it to require an API key.",
            env_var,
        )

    async def dependency(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
    ) -> None:
        expected = os.getenv(env_var, "").strip()
        if not expected:
            return

        provided = x_api_key
        if not provided and authorization:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() == "bearer":
                provided = token.strip()

        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
                headers={"WWW-Authenticate": "X-API-Key"},
            )

    return dependency
