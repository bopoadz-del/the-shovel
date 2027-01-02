"""Nightly UI regression for the sanitized UI-PHYS question set.

Drives the real React UI: login, upload fixture docs, pin hats, ask
A1 / B1 / E4 / G1 / G5, export H1. Assertions are the catalog's
``must`` / ``must_any`` / footer rules — same shapes as the confidential
Drive pack, fixture figures only.

Requires ``frontend/dist`` and Playwright browsers. Regular CI ignores
this directory (``--ignore=tests/browser``).
"""
from __future__ import annotations

from pathlib import Path

import pytest
pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Page, expect  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "ui_phys"

pytestmark = pytest.mark.browser


BOOTSTRAP_EMAIL = "ui-phys-bootstrap@example.com"
BOOTSTRAP_PASSWORD = "UiPhysBootstrap9!"


def _login(page: Page, base: str) -> None:
    """Sign in with the bootstrapped, already-verified account the fixture
    seeds via BOOTSTRAP_USER_EMAIL/PASSWORD (tests/browser/conftest.py).
    Registration now requires email verification, so the nightly signs in
    instead of registering a fresh account."""
    page.goto(f"{base}/login", wait_until="networkidle")
    expect(page.locator("#email")).to_be_visible(timeout=15_000)
    page.locator("#email").fill(BOOTSTRAP_EMAIL)
    page.locator("#password").fill(BOOTSTRAP_PASSWORD)
    page.get_by_role("button", name="Sign in").click()
    try:
        expect(page.get_by_role("heading", name="Projects")).to_be_visible(timeout=20_000)
    except AssertionError:
        notice = page.locator(".auth-error, .auth-notice").inner_text() if page.locator(".auth-error, .auth-notice").count() else ""
        raise AssertionError(
            f"login did not reach Projects; url={page.url} notice={notice!r} "
            f"body={page.locator('body').inner_text()[:500]!r}"
        ) from None


def _create_project(page: Page, name: str) -> None:
    page.get_by_role("button", name="+ New project").click()
    expect(page.locator("#proj-name")).to_be_visible()
    page.locator("#proj-name").fill(name)
    page.locator("#proj-client").fill("North Spur Demo")
    page.get_by_role("button", name="Create project").click()
    expect(page.locator("#proj-name")).to_have_count(0, timeout=15_000)
    page.get_by_role("link", name=f"Open project {name}").click()
    page.wait_for_url("**/projects/**", timeout=20_000)


def _show_documents(page: Page) -> None:
    """Open the project's document list in the sidebar: it is folded until the
    user opens it, and a folded list is on the page but not to be seen."""
    toggle = page.locator(".left-panel__docs-toggle")
    expect(toggle).to_be_visible(timeout=15_000)
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()
    expect(toggle).to_have_attribute("aria-expanded", "true")


def _upload(page: Page, *rel_names: str) -> None:
    """Add fixture files to the project, searchable from every chat. The
    session picker (#doc-file-input) keeps a file out of the project (#451)."""
    _show_documents(page)
    picker = page.locator("#doc-project-file-input")
    for name in rel_names:
        picker.set_input_files(str(FIXTURE_DIR / name))
        expect(page.locator(".doc-row__name").filter(has_text=name)).to_be_visible(
            timeout=30_000
        )
    _wait_docs_indexed(page, expected=len(rel_names))


def _wait_docs_indexed(page: Page, expected: int, timeout_ms: int = 20_000) -> None:
    """Poll GET /v1/projects/{id} until eager-index has chunked every upload."""
    page.wait_for_function(
        """async (expected) => {
          const token = localStorage.getItem('tf_token');
          const m = location.pathname.match(/\\/projects\\/([^/]+)/);
          if (!token || !m) return false;
          const r = await fetch('/v1/projects/' + m[1], {
            headers: { Authorization: 'Bearer ' + token },
          });
          if (!r.ok) return false;
          const proj = await r.json();
          const docs = proj.documents || [];
          const ready = docs.filter((d) => (d.chunk_count || 0) > 0);
          return ready.length >= expected;
        }""",
        arg=expected,
        timeout=timeout_ms,
    )


def _pin(page: Page, agent: str) -> None:
    box = page.locator(".chat-composer__textarea")
    box.click()
    box.fill(f"/{agent}")
    item = page.locator(".chat-composer__slash-item").filter(has_text=agent)
    expect(item.first).to_be_visible(timeout=10_000)
    item.first.click()
    expect(page.locator(".chat-composer__pin")).to_contain_text(agent)


def _ask(page: Page, text: str, timeout: float = 90_000) -> None:
    before = page.locator(".chat-bubble--assistant").count()
    box = page.locator(".chat-composer__textarea")
    box.fill(text)
    expect(box).to_have_value(text)
    page.locator(".chat-composer__send").click()
    # Stubbed replies can finish before the typing dots are observed.
    # Wait for a new assistant bubble (or an error), then for send to re-enable.
    expect(page.locator(".chat-bubble--assistant, .chat-bubble--error")).to_have_count(
        before + 1, timeout=int(timeout)
    )
    expect(box).to_be_enabled(timeout=timeout)
    if page.locator(".chat-bubble--error").count():
        raise AssertionError(
            f"assistant error bubble: {page.locator('.chat-bubble--error').last.inner_text()!r}"
        )


def _project_documents(page: Page) -> list[dict]:
    """The open project's documents as the platform serves them."""
    got = page.evaluate(
        """async () => {
          // Same order as frontend/src/lib/token.ts getToken().
          const token = sessionStorage.getItem('tf_token') ?? localStorage.getItem('tf_token');
          const m = location.pathname.match(/\\/projects\\/([^/]+)/);
          if (!token || !m) return { error: 'no token or project in ' + location.pathname };
          const r = await fetch('/v1/projects/' + m[1], {
            headers: { Authorization: 'Bearer ' + token },
          });
          const body = await r.json();
          return { status: r.status, path: location.pathname,
                   keys: Object.keys(body || {}), documents: body.documents };
        }"""
    )
    docs = got.get("documents")
    assert isinstance(docs, list) and docs, f"project documents not served: {got!r}"[:800]
    return docs


def _assert_sources_cite(page: Page, uploaded_name: str) -> None:
    """The Sources line cites the upload by the title the platform gives it
    (``display_title``: type + short id) and never by its file name; project
    file names stay out of citations (app/core/project_identity.py)."""
    from app.core.project_identity import display_title

    # The stored name keeps the stem; the extension may be the one the
    # bytes prove (upload_limits.typed_upload_name), so match on the stem.
    stem = Path(uploaded_name).stem
    all_docs = _project_documents(page)
    docs = [d for d in all_docs if Path(str(d.get("original_name") or "")).stem == stem]
    assert len(docs) == 1, (
        f"expected one upload with stem {stem!r}, got "
        f"{[d.get('original_name') for d in all_docs]!r}"
    )
    doc = docs[0]
    shown = display_title(str(doc["id"]), str(doc.get("doc_type") or ""))
    sources = page.locator(".sources-list")
    expect(sources).to_contain_text(shown, timeout=10_000)
    expect(sources).not_to_contain_text(stem)
    expect(sources).not_to_contain_text(str(doc.get("original_name")))
    expect(sources).not_to_contain_text(uploaded_name)


def _last_answer(page: Page) -> str:
    return page.locator(".chat-bubble--assistant").last.inner_text()


def _assert_case(page: Page, case: dict) -> None:
    body = _last_answer(page)
    for token in case.get("must") or []:
        assert token in body, f"missing {token!r} in:\n{body[:800]}"
    if case.get("must_any"):
        assert any(tok.lower() in body.lower() for tok in case["must_any"]), (
            f"none of {case['must_any']} in:\n{body[:800]}"
        )
    for banned in case.get("must_not") or []:
        assert banned.lower() not in body.lower(), f"invented {banned!r} in:\n{body[:800]}"
    # Answer rendered in the UI, not an empty/error bubble.
    expect(page.locator(".chat-bubble--error")).to_have_count(0)


@pytest.mark.timeout(240)
def test_ui_phys_nightly_login_upload_ask_export(page: Page, live_app, ui_phys_catalog):
    base = live_app["base"]
    cases = ui_phys_catalog["cases"]

    _login(page, base)
    expect(page.get_by_role("heading", name="Projects")).to_be_visible(timeout=15_000)

    _create_project(page, ui_phys_catalog["project_name"])
    expect(page.get_by_text("UI-PHYS Fixture").first).to_be_visible(timeout=15_000)

    _upload(page, "S1_contract_data.md", "S2_demolition_boq.md")

    # A1 — project-assistant contract QA
    _pin(page, cases["A1"]["agent"])
    _ask(page, cases["A1"]["ask"])
    _assert_case(page, cases["A1"])
    _assert_sources_cite(page, "S1_contract_data.md")

    # B1 — quantity-surveyor BOQ numeric QA
    _pin(page, cases["B1"]["agent"])
    _ask(page, cases["B1"]["ask"])
    _assert_case(page, cases["B1"])

    # E4 — construction-pm named calculator (waste factor 1.05)
    _pin(page, cases["E4"]["agent"])
    _ask(page, cases["E4"]["ask"])
    _assert_case(page, cases["E4"])

    # G1 — honest refusal: Schedule 10 is Not Used
    _pin(page, cases["G1"]["agent"])
    _ask(page, cases["G1"]["ask"])
    _assert_case(page, cases["G1"])

    # G5 — honest refusal: drawing not in the corpus
    _pin(page, cases["G5"]["agent"])
    _ask(page, cases["G5"]["ask"])
    _assert_case(page, cases["G5"])

    # H1 — conversation export is last-message-only ("Excerpt"). Footer
    # checks run on the left-panel export; the ACA figure lives on A1, so
    # we also download that bubble's Word file.
    from docx import Document

    with page.expect_download() as pending:
        page.get_by_title("Export this conversation as a .docx file").click()
    convo = pending.value
    assert convo.suggested_filename.endswith(".docx")
    convo_path = Path(live_app["data_dir"]) / "h1_conversation.docx"
    convo.save_as(str(convo_path))
    convo_text = "\n".join(p.text for p in Document(str(convo_path)).paragraphs)
    _env_banned = [
        t.strip()
        for t in __import__("os").getenv("UI_PHYS_FORBIDDEN", "").splitlines()
        if t.strip()
    ]
    for banned in list(cases["H1"]["footer_must_not"]) + _env_banned:
        assert banned not in convo_text, f"export footer leaked {banned!r}"
    assert "theshovel.ai" in convo_text.lower() or "Generated by The Shovel" in convo_text

    with page.expect_download() as pending:
        page.locator(".chat-bubble--assistant").first.get_by_label(
            "Download as Word document"
        ).click()
    a1 = pending.value
    assert a1.suggested_filename.endswith(".docx")
    a1_path = Path(live_app["data_dir"]) / "h1_a1.docx"
    a1.save_as(str(a1_path))
    a1_text = "\n".join(p.text for p in Document(str(a1_path)).paragraphs)
    for token in cases["H1"].get("must_any") or []:
        assert token in a1_text, f"A1 export missing {token!r} in:\n{a1_text[:800]}"
    for banned in list(cases["H1"]["footer_must_not"]) + _env_banned:
        assert banned not in a1_text, f"A1 export footer leaked {banned!r}"
