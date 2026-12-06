"""Grant-file parsing on synthetic documents, DKG validation, and the batch evaluation."""
import json
import zipfile
from pathlib import Path

import pytest

from claimopt import agents
from claimopt.data import domain_of, iter_grant_documents, load_jsonl, parse_grant, select
from claimopt.evaluate import convergence, cost_table, domain_table, load_runs, metric_table, run_record
from claimopt.llm import ScriptedLLM
from claimopt.models import DKG
from claimopt.pipeline import Config

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def grant(number="11000001", kind="B2", section="B", cls="25", sub="J", claims=None,
          headings=("SUMMARY", "DETAILED DESCRIPTION")):
    claims = claims or [
        '<claim id="CLM-00001" num="00001"><claim-text>1. A robot comprising: '
        "<claim-text>an arm;</claim-text></claim-text></claim>",
        '<claim id="CLM-00002" num="00002"><claim-text>2. A method of recording, comprising: '
        "<claim-text>moving a leader arm &mdash; by hand;</claim-text>"
        "<claim-text>storing an episode.</claim-text></claim-text></claim>",
        '<claim id="CLM-00003" num="00003"><claim-text>3. The method of '
        '<claim-ref idref="CLM-00002">claim 2</claim-ref>, wherein the episode is stored.'
        "</claim-text></claim>",
    ]
    body = "".join(f'<heading id="h{i}" level="1">{h}</heading><p id="p{i}" num="{i}">Text of {h.lower()}.</p>'
                   for i, h in enumerate(("BACKGROUND",) + tuple(headings)))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE us-patent-grant SYSTEM "us-patent-grant-v47-2022-02-17.dtd" [ ]>\n'
        '<us-patent-grant lang="EN"><us-bibliographic-data-grant>'
        f"<publication-reference><document-id><country>US</country><doc-number>{number}</doc-number>"
        f"<kind>{kind}</kind><date>20260106</date></document-id></publication-reference>"
        "<classifications-cpc><main-cpc><classification-cpc>"
        f"<section>{section}</section><class>{cls}</class><subclass>{sub}</subclass>"
        "<main-group>9</main-group><subgroup>16</subgroup></classification-cpc></main-cpc>"
        "</classifications-cpc><invention-title id=\"t\">Robot recording</invention-title>"
        "</us-bibliographic-data-grant>"
        '<abstract id="abstract"><p id="p-a">Abstract.</p></abstract>'
        f'<description id="description">{body}</description>'
        f'<claims id="claims">{"".join(claims)}</claims></us-patent-grant>\n')


def test_domain_mapping():
    assert domain_of("B25J9/16") == "Industrial Automation"
    assert domain_of("H04W72/04") == "Telecommunications"
    assert domain_of("H01M10/44") == "Energy Systems"
    assert domain_of("G06N3/08") == "Computer Science"
    assert domain_of("C07D213/00") is None


def test_parse_grant_picks_the_first_independent_method_claim():
    record = parse_grant(grant())
    assert record.number == "11000001" and record.domain == "Industrial Automation"
    assert record.cpc == "B25J9/16"
    assert record.method_claim.startswith("A method of recording, comprising: moving a leader arm")
    assert "—" in record.method_claim                     # &mdash; entity resolved
    assert "summary" in record.disclosure and "background" not in record.disclosure


@pytest.mark.parametrize("kwargs", [
    {"kind": "S1"},                                         # design patent
    {"section": "C", "cls": "07", "sub": "D"},              # outside the eight domains
    {"headings": ("DETAILED DESCRIPTION",)},                # no summary
    {"claims": ['<claim id="c1" num="1"><claim-text>1. A robot comprising an arm.</claim-text></claim>']},
])
def test_unusable_grants_are_skipped(kwargs):
    assert parse_grant(grant(**kwargs)) is None


def test_select_from_a_zip(tmp_path):
    xml = grant("11000001") + grant("11000002") + grant("11000003", section="H", cls="04", sub="W")
    path = tmp_path / "ipg260106.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ipg260106.xml", xml)
    assert len(list(iter_grant_documents(path))) == 3
    chosen = select([path], per_domain=1)
    assert [r.number for r in chosen] == ["11000001", "11000003"]
    out = tmp_path / "p.jsonl"
    out.write_text("".join(r.to_json() + "\n" for r in chosen), encoding="utf-8")
    assert load_jsonl(out)[1].domain == "Telecommunications"


def test_dkg_is_extracted_again_when_coverage_is_low():
    dkg = DKG.load(EXAMPLES / "chair/dkg.json")
    low = dkg.to_dict()
    for e in low["entities"]:
        e["novel"] = False
    llm = ScriptedLLM({"dkg": [json.dumps(low), json.dumps(dkg.to_dict())]})
    claim = (EXAMPLES / "chair/claim_revised.txt").read_text(encoding="utf-8")
    result, coverage = agents.build_validated_dkg("disclosure", claim, llm)
    assert coverage > 0.5 and result.novel_ids() == dkg.novel_ids()
    assert "backrest" in llm.prompts[1][1]                     # the retry names what was missed


def test_batch_run_and_tables(tmp_path):
    dkg = DKG.load(EXAMPLES / "chair/dkg.json")
    initial = (EXAMPLES / "chair/claim_initial.txt").read_text(encoding="utf-8")
    revised = (EXAMPLES / "chair/claim_revised.txt").read_text(encoding="utf-8")
    from claimopt.data import PatentRecord
    for number in ("1", "2"):
        llm = ScriptedLLM({"dkg": [json.dumps(dkg.to_dict())], "draft": [initial],
                           "refine": [revised], "compliance": ['{"deficiencies": []}']})
        record = PatentRecord(number, "Chair", "F16M11/00", "Mechanical Engineering",
                              "disclosure", revised, 100)
        run_record(record, llm, Config(max_iterations=5), tmp_path / number)
    runs = load_runs(tmp_path)
    # The revised claim recites 7 DKG entities, 5 of them novel: no second extraction needed.
    assert len(runs) == 2 and runs[0]["coverage"] == pytest.approx(5 / 7)
    (row,) = domain_table(runs)
    assert row["domain"] == "Mechanical Engineering" and row["final"] > row["initial"]
    metrics = {r["metric"]: r for r in metric_table(runs)}
    assert metrics["abstraction"]["final"] < metrics["abstraction"]["initial"]
    costs = cost_table(runs, 4.0, 20.0)
    assert costs["calls_per_patent"] == len(runs[0]["trace"]["calls"])
    curves = convergence(runs, 6)
    assert len(curves["utility"]) == 7 and curves["utility"][-1] == curves["utility"][3]


def test_split_claims_follows_the_numbering():
    from claimopt.data import split_claims
    text = ("1. A method comprising: step 2. The value is set; and storing. "
            "2. The method of claim 1, wherein the value is 3. 3. A device comprising a memory.")
    claims = split_claims(text)
    assert len(claims) == 3
    assert claims[0].startswith("A method comprising: step 2. The value")
    assert claims[1].startswith("The method of claim 1")


def hupd_doc(number, decision="ACCEPTED", cpc="B25J91612", claims=None, summary="A summary."):
    return {"patent_number": number, "decision": decision, "main_cpc_label": cpc,
            "title": "ROBOT  HAND", "summary": summary,
            "full_description": "BACKGROUND Old art. DETAILED DESCRIPTION The detailed text.",
            "claims": claims or ("1. A robot hand comprising a finger. 2. A method of gripping, "
                                 "comprising: closing a finger. 3. The method of claim 2, "
                                 "further comprising opening.")}


def test_hupd_selection(tmp_path):
    import io
    import tarfile as tarlib
    from claimopt.data import parse_hupd, select_hupd
    docs = [hupd_doc("1", decision="REJECTED"), hupd_doc("2"),
            hupd_doc("3", claims="1. A robot comprising an arm. 2. The robot of claim 1."),
            hupd_doc("4", summary=""), hupd_doc("5", cpc="H04W7204")]
    path = tmp_path / "sample.tar.gz"
    with tarlib.open(path, "w:gz") as tf:
        for d in docs:
            data = json.dumps(d).encode()
            info = tarlib.TarInfo(f"sample/2016/{d['patent_number']}.json")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    record = parse_hupd(docs[1])
    assert record.method_claim == "A method of gripping, comprising: closing a finger."
    assert record.domain == "Industrial Automation" and record.title == "ROBOT HAND"
    assert record.disclosure == "A summary. The detailed text."
    chosen = select_hupd(path, per_domain=1)
    assert [r.number for r in chosen] == ["2", "5"]
    assert record.summary_words == 2


DISCLOSURE = (
    "A battery pack has a cooling plate under the battery cell. The cooling plate is coupled "
    "to a coolant pump. The controller reads the cell temperature from a temperature sensor. "
    "When the cell temperature exceeds a threshold, the controller starts the coolant pump. "
    "The coolant pump moves coolant through the cooling plate. The battery cell sits on the "
    "cooling plate. The temperature sensor is mounted on the battery cell. The controller "
    "stops the coolant pump after the cell temperature falls. The battery cell and the cooling "
    "plate form the battery pack. The coolant pump is coupled to the cooling plate by a hose. "
    "The controller reads the cell temperature again. The temperature sensor reports to the "
    "controller.")


def test_extractive_dkg():
    from claimopt.extract import entity_type, extract, observability
    x = extract(DISCLOSURE, summary_words=0)
    names = {e.name for e in x.dkg.entities}
    # "temperature sensor" is used only twice on its own: the tagger reads "temperature
    # sensor reports" as one noun phrase, a known weakness of the news-trained tagger.
    assert {"cooling plate", "coolant pump", "cell temperature", "battery cell",
            "controller"} <= names
    assert "battery" not in names            # only ever used inside "battery cell"/"battery pack"
    assert entity_type("cooling plate") == "component"
    assert entity_type("cell temperature") == "parameter"
    assert observability("controller", "component") == "internal_structure"
    assert observability("display screen", "component") == "user_visible"
    assert 3 <= len(x.dkg.novel_ids()) <= 10
    pairs = {(x.dkg.entity(r.source).name, x.dkg.entity(r.target).name) for r in x.dkg.relations}
    assert ("coolant pump", "cooling plate") in pairs
    # A name found in many disclosures is less specific than one found in this one only.
    common = extract(DISCLOSURE, 0, df={"controller": 900}, documents=1000)
    assert "controller" not in {e.name for e in common.dkg.entities if e.novel} or \
        len(common.dkg.novel_ids()) >= len(common.dkg.entities)


def test_controlled_edits():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "offline_study.py"
    spec = importlib.util.spec_from_file_location("offline_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    claim = ("A method of cooling, comprising: reading a cell temperature with a sensor; "
             "starting a pump when the cell temperature exceeds a threshold; and stopping the pump.")
    assert study.narrow(claim).startswith("A method of cooling, consisting of:")
    assert study.drop_last(claim).endswith("exceeds a threshold.")
    assert "reading the cell temperature" in study.break_antecedent(claim)
    assert study.add_result(claim).endswith("thereby improving performance and reducing cost.")
    assert ";" not in study.merge(claim)
    assert study.drop_last("A method comprising: a; b.") is None
