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

"""Minimal HTTP client for the root-agent REST API (manual / smoke testing)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="POST /api/v1/chat to the root agent API.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("ROOT_AGENT_API_BASE_URL", "http://127.0.0.1:8100"),
        help="Root agent API base URL (no trailing slash).",
    )
    parser.add_argument(
        "--message",
        "-m",
        default="Who are you?",
        help="User message to send.",
    )
    parser.add_argument(
        "--user-id",
        default="client_demo_user",
        help="user_id for session scoping.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Existing session id for multi-turn (optional).",
    )
    args = parser.parse_args()

    url = f"{args.base_url.rstrip('/')}/api/v1/chat"
    payload: dict = {
        "message": args.message,
        "user_id": args.user_id,
    }
    if args.session_id:
        payload["session_id"] = args.session_id

    with httpx.Client(timeout=600.0) as client:
        r = client.post(url, json=payload)
        print("HTTP", r.status_code)
        try:
            data = r.json()
        except json.JSONDecodeError:
            print(r.text)
            raise SystemExit(1)
        print(json.dumps(data, indent=2))
        if r.status_code >= 400:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
