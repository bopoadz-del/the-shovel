"""GET /blocks lists the blocks that are loaded, and leaves containers to
the Block Store."""
import pytest

from app.core.universal_base import UniversalContainer


@pytest.mark.parametrize("gone", ["code", "sandbox"])
def test_the_listing_names_no_removed_block(gone):
    from app.routers.blocks import list_blocks
    listing = list_blocks()
    named = {b["name"] for b in listing["blocks"]}
    named |= {name for names in listing["categories"].values() for name in names}
    assert listing["blocks"] and gone not in named


@pytest.mark.parametrize("kept", ["chat", "web"])
def test_the_listing_leaves_containers_out(monkeypatch, kept):
    from app.blocks import BLOCK_REGISTRY
    from app.routers import blocks as listing_route

    class _Container(UniversalContainer):
        name = "a_container"

    monkeypatch.setattr(listing_route, "get_all_blocks",
                        lambda: {kept: BLOCK_REGISTRY[kept], "a_container": _Container})
    listing = listing_route.list_blocks()
    assert [b["name"] for b in listing["blocks"]] == [kept]
    assert listing["total"] == 1 and "error" not in listing["blocks"][0]
