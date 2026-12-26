"""The schedule-from-brief export endpoint backs the chat 'Schedule (Excel)'
download offer: it runs the deterministic generate_wbs, bridges it, and returns
a cost-loaded workbook (CPM + man-days S-curve + manpower histogram + milestones).
"""
from __future__ import annotations

import io

import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests._dev_key import DEV_KEY


@pytest.fixture(autouse=True)
def _no_provider_egress(monkeypatch):
    # The schedule-from-document / brief endpoints synthesise via the provider;
    # the net guard records that call. Stand in for "no provider" so nothing
    # leaves. A per-test complete_json fake (for the brief->WBS path) still wins,
    # because it is applied after this autouse fixture.
    from tests import _no_provider
    _no_provider.install(monkeypatch)

H = {"Authorization": "Bearer " + DEV_KEY}
_XLSX_MEDIA = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _pid(client):
    r = client.post("/v1/projects", json={"name": "Sched Export", "client": "ACME"}, headers=H)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_schedule_from_brief_returns_valid_workbook(client):
    # PR#3: schedule-from-brief derives from structured scope, not a template.
    # Pass the measured BOQ demolition/site-clearance scope (a prose brief with
    # no scope is 422 — see test_schedule_from_brief_no_scope_is_422).
    pid = _pid(client)
    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-brief",
        json={"brief": "high-level WBS for the demolition and site clearance bill of quantities scope",
              "target_count": 40, "start_date": "2026-01-05",
              "work_weekdays": [6, 0, 1, 2, 3],
              # A completion is dated only when every activity has a duration.
              "duration_overrides": {"clearance": 5, "trees": 3, "fence": 4},
              "boq_items": [
                  {"item_key": "D110", "description": "General site clearance", "quantity": 1, "unit": "item"},
                  {"item_key": "D290.1", "description": "Removal of trees in existing sidewalks", "quantity": 12, "unit": "nr"},
                  {"item_key": "D549.2", "description": "Removal of existing chain link fence", "quantity": 340, "unit": "m"},
              ]},
        headers=H,
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == _XLSX_MEDIA
    assert r.content[:2] == b"PK"
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    assert {"L2 Schedule", "Cost Loading", "Manpower Histogram", "Milestones", "Summary"} <= set(wb.sheetnames)
    # honest S-curve = a line chart on the progress-baseline sheet
    from openpyxl.chart import LineChart
    assert any(isinstance(c, LineChart) for c in wb["Cost Loading"]._charts)
    # milestones are dated when a start_date is supplied
    ms_txt = "\n".join(str(c.value) for row in wb["Milestones"].iter_rows()
                       for c in row if c.value is not None)
    assert "PROJECT COMPLETION" in ms_txt and "2026-" in ms_txt


def test_two_different_boqs_give_two_different_workbooks(client):
    """Route-level two-input pin (S-1 rework-1 #4): two different BOQ inputs
    produce two different, input-derived workbooks — the route does not emit a
    fixed template."""
    pid = _pid(client)

    def _names(boq):
        r = client.post(
            f"/v1/projects/{pid}/export/schedule-from-brief",
            json={"brief": "WBS from the project BOQ scope", "boq_items": boq,
                  "target_count": 40, "start_date": "2026-01-05"},
            headers=H,
        )
        assert r.status_code == 200, r.text
        wb = openpyxl.load_workbook(io.BytesIO(r.content))
        ws = wb["L2 Schedule"]
        return "\n".join(
            str(c.value) for row in ws.iter_rows() for c in row if c.value is not None
        )

    concrete = _names([
        {"item_key": "E10", "description": "Reinforced concrete to foundations", "quantity": 340, "unit": "m3"},
        {"item_key": "E20", "description": "Mass concrete fill", "quantity": 55, "unit": "m3"},
    ])
    paving = _names([
        {"item_key": "R10", "description": "Asphalt wearing course to carriageway", "quantity": 1200, "unit": "m2"},
    ])
    assert "concrete" in concrete.lower()
    assert "asphalt" in paving.lower() or "carriageway" in paving.lower()
    assert concrete != paving  # different inputs -> different schedules


def test_no_day_rate_means_no_cost_column(client):
    pid = _pid(client)
    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-brief",
        json={"brief": "high-level WBS for the demolition and site clearance bill of quantities scope",
              "target_count": 30,
              "boq_items": [
                  {"item_key": "D110", "description": "General site clearance", "quantity": 1, "unit": "item"},
                  {"item_key": "D549.2", "description": "Removal of existing chain link fence", "quantity": 340, "unit": "m"},
              ]},
        headers=H,
    )
    assert r.status_code == 200, r.text
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    summ = "\n".join(str(c.value) for row in wb["Summary"].iter_rows()
                     for c in row if c.value is not None)
    assert "Total Cost" not in summ and "Total Man-days" in summ


def test_schedule_from_brief_derives_with_egress_else_422(client, monkeypatch):
    # 1030Z re-point: with the egress configured a prose brief is structured
    # into a derived schedule (200); 422 only for a brief with no derivable
    # scope.
    from app.core import llm_client

    async def fake(system, user, **k):
        if "excavate" in (user or "").lower():
            return {"activities": [
                {"name": "Excavate", "source_span": "excavate the site", "duration_days": 5, "predecessors": []},
            ]}
        return {"activities": []}
    monkeypatch.setattr(llm_client, "complete_json", fake)

    pid = _pid(client)
    ok = client.post(
        f"/v1/projects/{pid}/export/schedule-from-brief",
        json={"brief": "First excavate the site.", "target_count": 40},
        headers=H,
    )
    assert ok.status_code == 200, ok.text

    no_scope = client.post(
        f"/v1/projects/{pid}/export/schedule-from-brief",
        json={"brief": "hyperscale data center", "target_count": 40},
        headers=H,
    )
    assert no_scope.status_code == 422, no_scope.text


def test_schedule_from_brief_no_input_is_computed_400(client):
    # No brief, no BOQ, no conversation -> computed 400 naming the missing input.
    pid = _pid(client)
    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-brief",
        json={"brief": "", "target_count": 40},
        headers=H,
    )
    assert r.status_code == 400, r.text
    body = r.text.lower()
    assert "brief" in body and "boq" in body and "conversation" in body


def test_schedule_from_document_structures_the_document_text(client, tmp_path, monkeypatch):
    """rework-2 #4: the document TEXT itself is STRUCTURED into activities (not
    only lead times) — the structurer receives the doc text, so an activity the
    document names appears in the schedule. Reverting the doc_text merge would
    starve the structurer and this activity would vanish."""
    from docx import Document
    from app.core import projects as store
    from app.core import llm_client

    async def fake(system, user, **k):
        if "excavate the basement" in (user or "").lower():
            return {"activities": [
                {"name": "Excavate basement", "source_span": "excavate the basement",
                 "duration_days": 8, "predecessors": []},
            ]}
        return {"activities": []}
    monkeypatch.setattr(llm_client, "complete_json", fake)

    pid = _pid(client)
    doc_path = tmp_path / "scope.docx"
    d = Document()
    d.add_paragraph("Scope of works.")
    d.add_paragraph("First excavate the basement, then pour the raft.")
    d.save(str(doc_path))
    did = store.add_document(pid, "scope.docx", doc_path.name, str(doc_path))["id"]

    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-document",
        json={"document_ids": [did], "target_count": 40, "start_date": "2026-01-05"},
        headers=H,
    )
    assert r.status_code == 200, r.text
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    txt = "\n".join(str(c.value) for row in wb["L2 Schedule"].iter_rows()
                    for c in row if c.value is not None)
    assert "Excavate basement" in txt


def test_schedule_from_document_injects_extracted_lead_times(client, tmp_path):
    """A BOD/RFP with real equipment lead times drives long-lead procurement +
    target milestones in the workbook (the document_engine -> schedule wiring)."""
    from docx import Document
    from app.core import projects as store

    pid = _pid(client)
    doc_path = tmp_path / "BOD.docx"
    d = Document()
    for line in [
        "Anthropic Data Center Basis of Design.",
        "The standby generator SHALL have a 200 day manufacturing lead time.",
        "Chillers require 150 days lead time before installation.",
        "MV switchgear has a 120 day manufacturing lead time.",
        "Initial capacity operational by December 2027.",
    ]:
        d.add_paragraph(line)
    d.save(str(doc_path))
    did = store.add_document(pid, "BOD.docx", doc_path.name, str(doc_path))["id"]

    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-document",
        json={"document_ids": [did], "target_count": 80,
              "project_type": "data_center", "start_date": "2026-01-05"},
        headers=H,
    )
    assert r.status_code == 200, r.text
    # real lead times extracted + injected (generator/chiller/switchgear)
    assert int(r.headers.get("X-Procurement-Items", "0")) >= 2
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    l2 = "\n".join(str(c.value) for row in wb["L2 Schedule"].iter_rows()
                   for c in row if c.value is not None)
    assert "long-lead" in l2.lower(), "procurement activities must appear in the L2 schedule"


def test_schedule_from_brief_and_two_documents_are_both_structured(client, tmp_path, monkeypatch):
    """ORDERS_1200Z b: a brief AND two documents in one request are BOTH
    structured and merged under [brief]/[documents] source tags; each source's
    activities appear in the schedule. Dropping the brief, dropping the doc
    text, or stripping the tags must fail."""
    from docx import Document
    from app.core import projects as store
    from app.core import llm_client

    seen = {}

    async def fake(system, user, **k):
        seen["user"] = user or ""
        low = (user or "").lower()
        acts = []
        if "excavate the basement" in low:
            acts.append({"name": "Excavate basement", "source_span": "excavate the basement", "duration_days": 5, "predecessors": []})
        if "pour the raft" in low:
            acts.append({"name": "Pour raft", "source_span": "pour the raft", "duration_days": 6, "predecessors": []})
        if "erect the steel frame" in low:
            acts.append({"name": "Erect steel", "source_span": "erect the steel frame", "duration_days": 7, "predecessors": []})
        return {"activities": acts}
    monkeypatch.setattr(llm_client, "complete_json", fake)

    pid = _pid(client)

    def _doc(nm, line):
        p = tmp_path / nm
        d = Document()
        d.add_paragraph(line)
        d.save(str(p))
        return store.add_document(pid, nm, p.name, str(p))["id"]

    d1 = _doc("scopeA.docx", "First excavate the basement on site.")
    d2 = _doc("scopeB.docx", "Then pour the raft foundation.")

    r = client.post(
        f"/v1/projects/{pid}/export/schedule-from-document",
        json={"document_ids": [d1, d2],
              "brief": "The programme must erect the steel frame.",
              "target_count": 40, "start_date": "2026-01-05"},
        headers=H,
    )
    assert r.status_code == 200, r.text
    assert "[brief]" in seen["user"] and "[documents]" in seen["user"]
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    txt = "\n".join(str(c.value) for row in wb["L2 Schedule"].iter_rows()
                    for c in row if c.value is not None)
    assert "Excavate basement" in txt    # document 1
    assert "Pour raft" in txt            # document 2
    assert "Erect steel" in txt          # the brief


_CLEARANCE_BOQ = [
    {"item_key": "D110", "description": "General site clearance", "quantity": 1, "unit": "item"},
    {"item_key": "D549.2", "description": "Removal of existing chain link fence", "quantity": 340, "unit": "m"},
]


def _milestone_dates(content):
    wb = openpyxl.load_workbook(io.BytesIO(content))
    ms = wb["Milestones"]
    headers = [c.value for c in ms[3]]
    return wb, ms, (headers.index("Finish Date") if "Finish Date" in headers else None)


@pytest.mark.parametrize("profile_week, request_week, weekdays", [
    ([6, 0, 1, 2, 3], None, {6, 0, 1, 2, 3}),          # the project profile's own week
    ([6, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3], {5, 6, 0, 1, 2, 3}),  # the request's week wins
])
def test_schedule_export_dates_follow_the_projects_declared_week(client, profile_week, request_week, weekdays):
    from datetime import date

    from app.core.projects import set_project_profile
    pid = _pid(client)
    set_project_profile(pid, {"working_week": {"work_weekdays": profile_week}})
    body = {"brief": "WBS from the project BOQ scope", "boq_items": _CLEARANCE_BOQ,
            "target_count": 40, "start_date": "2027-01-03",
            "duration_overrides": {"clearance": 5, "fence": 4}}
    if request_week is not None:
        body["work_weekdays"] = request_week
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-brief", json=body, headers=H)
    assert r.status_code == 200, r.text
    _wb, ms, col = _milestone_dates(r.content)
    assert col is not None
    dates = [row[col] for row in ms.iter_rows(min_row=4, values_only=True) if row[col]]
    assert dates and all(date.fromisoformat(d).weekday() in weekdays for d in dates)


@pytest.mark.parametrize("start_date", ["2027-01-03", "2027-02-07"])
def test_schedule_export_without_a_week_gives_no_dates_and_says_why(client, start_date):
    pid = _pid(client)
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-brief",
                    json={"brief": "WBS from the project BOQ scope", "boq_items": _CLEARANCE_BOQ,
                          "target_count": 40, "start_date": start_date}, headers=H)
    assert r.status_code == 200, r.text
    wb, ms, col = _milestone_dates(r.content)
    assert col is None
    assert "need the project's working week" in str(ms["A2"].value)
    assert wb["Cost Loading"].cell(3, 1).value == "Working day"


@pytest.mark.parametrize("week, words", [([6, 6, 0], "name a weekday twice"),
                                         ([7, 0], "are not weekdays")])
def test_schedule_export_refuses_a_week_that_is_not_one(client, week, words):
    pid = _pid(client)
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-brief",
                    json={"brief": "WBS from the project BOQ scope", "boq_items": _CLEARANCE_BOQ,
                          "start_date": "2027-01-03", "work_weekdays": week}, headers=H)
    assert r.status_code == 422
    assert words in r.text


# The export handlers in app.routers.exports that carry the project's week.
# Each is reached through its own route; the tests below drive the route and
# its first refusal, so a mutant of the handler is seen by this file.
_EXPORT_HANDLERS = [
    ("/v1/projects/{project_id}/export/cost-schedule", "export_cost_schedule"),
    ("/v1/projects/{project_id}/export/schedule-from-brief", "export_schedule_from_brief"),
    ("/v1/projects/{project_id}/export/schedule-from-document", "export_schedule_from_document"),
    ("/v1/projects/{project_id}/export/schedule-from-boq", "export_schedule_from_boq"),
]


@pytest.mark.parametrize("path, handler", _EXPORT_HANDLERS)
def test_each_schedule_export_route_is_served_by_its_handler(path, handler):
    from app.routers import exports
    served = [r.endpoint for r in app.routes
              if getattr(r, "path", None) == path and "POST" in getattr(r, "methods", ())]
    assert served and served[0] is getattr(exports, handler)


_TWO_ACTS = [
    {"id": "1", "wbs": "1", "name": "Mobilization", "duration": 10,
     "predecessors": [], "cost": 50000, "manpower": 8},
    {"id": "2", "wbs": "2", "name": "Earthworks", "duration": 20,
     "predecessors": ["1"], "cost": 200000, "manpower": 16},
]


@pytest.mark.parametrize("week, days_per_week", [([6, 0, 1, 2, 3], 5),
                                                 ([5, 6, 0, 1, 2, 3], 6)])
def test_export_cost_schedule_buckets_by_the_declared_week(client, week, days_per_week):
    # export_cost_schedule: the S-curve periods are the project's own weeks,
    # so 30 working days fill 6 Sun-Thu weeks or 5 Sat-Thu weeks.
    pid = _pid(client)
    r = client.post(f"/v1/projects/{pid}/export/cost-schedule",
                    json={"activities": _TWO_ACTS, "start_date": "2027-01-03",
                          "work_weekdays": week}, headers=H)
    assert r.status_code == 200, r.text
    ws = openpyxl.load_workbook(io.BytesIO(r.content))["Cost Loading"]
    assert ws.cell(3, 1).value == "Week"
    periods = [row[0] for row in ws.iter_rows(min_row=4, values_only=True)
               if isinstance(row[0], int)]
    assert len(periods) == -(-30 // days_per_week)


@pytest.mark.parametrize("week", [[6, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3]])
def test_export_cost_schedule_without_activities_is_400(client, week):
    pid = _pid(client)
    r = client.post(f"/v1/projects/{pid}/export/cost-schedule",
                    json={"activities": [], "work_weekdays": week}, headers=H)
    assert r.status_code == 400
    assert "activities is required" in r.text


@pytest.mark.parametrize("activity", ["Excavate north pit", "Pour south raft"])
def test_export_schedule_from_brief_refuses_another_projects_conversation(client, activity):
    # export_schedule_from_brief: a staged WBS bound to project B is not
    # exported from project A's route, whatever it holds.
    from app.core.conversation_wbs import stage_conversation_wbs
    a_pid, b_pid = _pid(client), _pid(client)
    cid = f"ws-{b_pid}"
    stage_conversation_wbs(cid, {"activities": [
        {"id": "A1", "name": activity, "duration_days": 5, "predecessors": []}]})
    r = client.post(f"/v1/projects/{a_pid}/export/schedule-from-brief",
                    json={"conversation_id": cid, "work_weekdays": [6, 0, 1, 2, 3]},
                    headers=H)
    assert r.status_code == 404
    assert "Conversation not found" in r.text


@pytest.mark.parametrize("week", [[6, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3]])
def test_export_schedule_from_document_without_documents_is_400(client, week):
    pid = _pid(client)
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-document",
                    json={"document_ids": [], "work_weekdays": week}, headers=H)
    assert r.status_code == 400
    assert "document_ids is required" in r.text


@pytest.mark.parametrize("week", [[6, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3]])
def test_export_schedule_from_boq_without_a_stored_file_is_404(client, week):
    from app.core import projects as store
    pid = _pid(client)
    did = store.add_document(pid, "boq.xlsx")["id"]
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-boq",
                    json={"document_id": did, "manhours_per_unit": {"concrete": 1.0},
                          "work_weekdays": week}, headers=H)
    assert r.status_code == 404
    assert "document not found" in r.text


@pytest.mark.parametrize("bad", [5, {"days": [0, 1, 2]}])
def test_schedule_export_with_a_profile_week_of_the_wrong_shape_is_a_refusal_not_a_500(client, bad):
    # "5" meaning "5 days a week" held on the project profile: the export
    # names the expected form (422), never a 500 or a raw TypeError.
    from app.core.projects import set_project_profile
    pid = _pid(client)
    set_project_profile(pid, {"working_week": {"work_weekdays": bad}})
    r = client.post(f"/v1/projects/{pid}/export/schedule-from-brief",
                    json={"brief": "WBS from the project BOQ scope", "boq_items": _CLEARANCE_BOQ,
                          "target_count": 40, "start_date": "2027-01-03"}, headers=H)
    assert r.status_code == 422, r.text
    assert "work_weekdays" in r.text and "list" in r.text
