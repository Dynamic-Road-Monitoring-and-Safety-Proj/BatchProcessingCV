import json

import pytest

from patrol.run import main, parse_args
from patrol.tests.conftest import BUCKET, STAGE
from patrol.tests.factory import phone_sim_objects

ROOT = "_pipeline_test/cli/"


def test_args_from_environment(monkeypatch):
    monkeypatch.setenv("PATROL_STAGE", "dev")
    monkeypatch.setenv("PATROL_MODE", "sweep")
    args = parse_args(["--root", "_pipeline_test/x"])
    assert (args.stage, args.mode, args.root, args.bucket, args.region) == ("dev", "sweep", "_pipeline_test/x/", "rdcm.s3", "ap-south-1")


def test_stage_is_required(monkeypatch):
    monkeypatch.delenv("PATROL_STAGE", raising=False)
    with pytest.raises(SystemExit):
        parse_args([])


def test_test_data_never_goes_into_prod_tables():
    with pytest.raises(SystemExit):
        parse_args(["--stage", "prod", "--root", "_pipeline_test/e2e-1/"])


def test_cli_run_prints_one_json_summary(s3, ddb, capsys):
    for key, body in phone_sim_objects(ROOT).items():
        s3.put_object(Bucket=BUCKET, Key=key, Body=body)
    assert main(["--stage", STAGE, "--root", ROOT, "--bucket", BUCKET]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (summary["event"], summary["status"], summary["events_written"], summary["root"]) == ("patrol_run", "ok", 6, ROOT)
