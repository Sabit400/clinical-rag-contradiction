import json
from pathlib import Path

from contradiction_detector import detect_contradictions_for_patient, run_on_corpus
from fastapi.testclient import TestClient

DATA = Path(__file__).resolve().parents[1] / "data"


def note(index, allergy="Patient reports allergy to latex.", meds="Current medications: Warfarin 5mg daily."):
    return {"note_index": index, "text": f"Allergies: {allergy}\nMedications: {meds}"}


def test_consistent_notes_are_not_flagged():
    assert detect_contradictions_for_patient([note(0), note(1)]) == []


def test_allergy_conflict_is_flagged():
    flags = detect_contradictions_for_patient([note(0), note(1, "No known drug allergies (NKDA).")])
    assert [f["type"] for f in flags] == ["allergy"]


def test_only_a_restarted_medication_is_flagged():
    stopped = note(1, meds="Warfarin discontinued due to adverse effect.")
    assert detect_contradictions_for_patient([note(0), stopped]) == []
    flags = detect_contradictions_for_patient([note(0), stopped, note(2)])
    assert [f["type"] for f in flags] == ["medication"]


def test_reported_counts_on_the_corpus():
    notes = json.loads((DATA / "clinical_notes.json").read_text())
    truth = json.loads((DATA / "contradiction_ground_truth.json").read_text())
    found = {(f["patient_id"], f["type"]) for f in run_on_corpus(notes)}
    expected = {(g["patient_id"], g["type"]) for g in truth}
    assert (len(expected), len(found & expected), len(found - expected)) == (22, 20, 0)


def test_api_query():
    import app

    client = TestClient(app.app)
    ok = client.post("/query", json={"patient_id": "PT0000", "query": "drug allergies?"})
    assert ok.status_code == 200 and ok.json()["contradiction_flags_for_patient"]
    assert client.post("/query", json={"patient_id": "nobody", "query": "x"}).status_code == 404
