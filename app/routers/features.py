"""Which switchable blocks are on (``app.core.features``).

- ``GET /v1/features``: the names that are on, for a signed-in caller. The
  page shows a block's buttons and panels only when its name is listed.
- ``GET /v1/admin/features``: every block for an admin, with its switch,
  whether it is on, and the settings still missing, by name. Never a value.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException

from app.core import features
from app.dependencies import require_api_key, require_user

router = APIRouter()


@router.get("/v1/features")
def features_on(auth: dict = Depends(require_user)) -> Dict[str, Any]:
    return {"on": features.all_on()}


@router.get("/v1/admin/features")
def admin_features(auth: dict = Depends(require_api_key)) -> Dict[str, Any]:
    if auth.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return {"features": features.report()}
