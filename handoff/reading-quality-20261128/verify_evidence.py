"""Verify the handoff archive and optionally extract into a new directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--extract", type=Path)
args = parser.parse_args()
manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
payload = (HERE / "evidence.zip").read_bytes()
assert hashlib.sha256(payload).hexdigest() == manifest["archive_sha256"], "Archive hash mismatch"
with ZipFile(io.BytesIO(payload)) as archive:
    assert len(archive.namelist()) == len(set(archive.namelist()))
    assert set(archive.namelist()) == set(manifest["files"])
    for name, details in manifest["files"].items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts and "\\" not in name
        data = archive.read(name)
        assert len(data) == details["bytes"], name
        assert hashlib.sha256(data).hexdigest() == details["sha256"], name
    def read(name):
        return json.loads(archive.read(name).decode("utf-8-sig"))
    audit = read("expanded-2000-reading-audit.json")
    original_sample = read("expanded-2000-original-sample.json")
    corrected_sample = read("expanded-corrected-evaluation/sample.json")
    original_report = read("expanded-evaluation-20261128.json")
    report = read("expanded-corrected-evaluation/report.json")
    assert len(audit["rows"]) == len(original_sample) == len(corrected_sample) == 2000
    ids = [r["id"] for r in original_sample]
    assert len(set(ids)) == 2000
    assert [r["id"] for r in audit["rows"]] == [r["id"] for r in corrected_sample] == ids
    assert audit["summary"]["reviewed"] == 2000 and audit["summary"]["flagged"] == 411
    assert sum(bool(r["audit_unresolved"]) for r in corrected_sample) == 218
    assert sum(a["plain"] != b["plain"] for a, b in zip(original_sample, corrected_sample)) == 228
    assert sum(a["target"] != b["target"] for a, b in zip(original_sample, corrected_sample)) == 5
    for epoch in ("ep4", "ep5", "ep6"):
        rows = report["rows"][epoch]
        assert [r["id"] for r in rows] == ids
        for row, sample in zip(rows, corrected_sample):
            assert row["plain_input"] == sample["plain"] and row["target"] == sample["target"]
        for name, subset, field in (
            ("plain_all", rows, "plain_edits"),
            ("paired_plain", [r for r in rows if "edits" in r], "plain_edits"),
            ("paired_context_target", [r for r in rows if "edits" in r], "edits"),
        ):
            metric = report["summary"][epoch][name]
            assert metric["n"] == len(subset)
            assert metric["exact"] == sum(r[field] == 0 for r in subset)
            assert metric["edits"] == sum(r[field] for r in subset)
            assert metric["chars"] == sum(len(r["target"]) for r in subset)
        assert [r["id"] for r in original_report["rows"][epoch]] == ids
    print("Verified", len(manifest["files"]), "files; 2000 audit rows; 3 epochs of evaluation results.")
    if args.extract:
        destination = args.extract.resolve()
        if destination.exists():
            parser.error("Extraction destination already exists; choose a new directory")
        destination.mkdir(parents=True)
        archive.extractall(destination)
        print("Extracted to", destination)
