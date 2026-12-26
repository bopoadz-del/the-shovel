"""Read who is an admin on the live service, or set one account's role.

Called by ``.github/workflows/user-role.yml``. The Admin page changes a role
too, but only for someone who is already an admin; this is the way in when
nobody who can sign in is one.

This repository is public, so its run logs are public pages. An address or a
name is never printed. An account is told apart by its id, its role, the day
it was made, how long its address is, and whether the address is on the
service's own domain. The operator picks the id from those.

``--execute`` sets the role through ``POST /v1/admin/users/{id}/role``, which
the app audit-logs, then reads the account back and fails unless it holds the
role. Without it nothing is written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from ops_public_view import render

ROLES = ("user", "admin")
_PAGE = 50

#: (method, path, body) -> the parsed answer.
Call = Callable[[str, str, "dict[str, Any] | None"], "dict[str, Any]"]


class Refused(Exception):
    """The request cannot be carried out; the reason holds no address."""


def caller(base_url: str, key: str) -> Call:
    def call(method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        request = urllib.request.Request(
            base_url.rstrip("/") + path, method=method,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "service-maintenance"})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as exc:
            # The answer's own words may name the account: only its status is told.
            raise Refused(f"{method} answered HTTP {exc.code}") from None
    return call


def accounts(call: Call) -> list[dict[str, Any]]:
    """Every account, page by page."""
    found: list[dict[str, Any]] = []
    while True:
        page = call("GET", f"/v1/admin/users?limit={_PAGE}&offset={len(found)}", None)
        found.extend(page["users"])
        if not page["users"] or len(found) >= page["total"]:
            return found


def public_line(account: dict[str, Any], host: str) -> str:
    address = str(account.get("email") or "")
    own = address.rpartition("@")[2].lower() == host.lower()
    return (f"- id={render(account['id'])} role={render(account['role'])} "
            f"made={render(str(account.get('created_at') or '')[:10])} "
            f"verified={render(bool(account.get('email_verified')))} "
            f"own_domain={render(own)} address_length={len(address)}")


def set_role(call: Call, user_id: str, role: str) -> bool:
    """Give the account the role and read it back. True when it changed."""
    if role not in ROLES:
        raise Refused(f"role must be one of {', '.join(ROLES)}")
    if user_id not in {account["id"] for account in accounts(call)}:
        raise Refused("no account has this id; nothing was written")
    answer = call("POST", f"/v1/admin/users/{urllib.parse.quote(user_id, safe='')}/role", {"role": role})
    now = {account["id"]: account["role"] for account in accounts(call)}
    if now.get(user_id) != role:
        raise Refused("the account does not hold the role after the write")
    return bool(answer.get("changed"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user-id", default="")
    parser.add_argument("--role", default="", choices=("", *ROLES))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    base_url = os.environ["BASE_URL"]
    call = caller(base_url, os.environ["CEREBRUM_MASTER_KEY"])
    host = urllib.parse.urlsplit(base_url).hostname or ""
    try:
        if args.execute:
            if not args.user_id or not args.role:
                raise Refused("a write needs both an account id and a role; nothing was written")
            changed = set_role(call, args.user_id, args.role)
            print("role written and read back" if changed else "the account already held this role; nothing changed")
        # The route lists by address; that order would hint at the addresses.
        for account in sorted(accounts(call), key=lambda a: (str(a.get("created_at") or ""), a["id"])):
            print(public_line(account, host))
    except Refused as exc:
        print(f"::error::REFUSED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
