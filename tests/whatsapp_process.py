"""One real server process for the WhatsApp tests: the app as it runs, with
the model and Meta's address scripted. ``python -m tests.whatsapp_process PORT META_URL LOG``."""
import asyncio
import json
import sys

import pytest
import uvicorn

from app.agents.driver import llm
from app.core import privileges
from app.core.whatsapp import client, service
from tests.lane5_core_support import install_driver_stream


def main(port: str, meta_url: str, log: str) -> None:
    async def call(_agent, messages, _offered, model="", timeout=120.0):
        question = [m["content"] for m in messages if m["role"] == "user"][-1]
        with open(log, "a", encoding="utf-8") as seen:
            seen.write(json.dumps([port, privileges.caller_user(), question]) + "\n")
        await asyncio.sleep(0.3)  # long enough for the other process to look
        return {"status": "success", "message": {"content": f"Answer for {privileges.caller_user()}: {question}"}}

    patch = pytest.MonkeyPatch()
    install_driver_stream(patch)
    patch.setattr(llm, "call", call)
    patch.setattr(client, "_BASE", meta_url)
    patch.setattr(service, "PAIR_S", 0.1)
    from app.main import app

    uvicorn.run(app, host="127.0.0.1", port=int(port), log_level="warning")


if __name__ == "__main__":
    main(*sys.argv[1:])
