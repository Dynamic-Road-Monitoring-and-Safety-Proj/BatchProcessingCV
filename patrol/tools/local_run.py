"""Run the pipeline on a local copy of S3 objects, entirely offline (in-memory AWS via moto).

    python -m patrol.tools.local_run --mirror ../_s3_samples [--root _pipeline_test/e2e-1790862971/] [--out patrol/_local/out]

`--mirror` is a folder whose relative paths are S3 keys (what `aws s3 sync` produces). Every file
is loaded into a fake bucket, the pipeline runs against fake DynamoDB tables, and the tables are
written to --out as JSON. No AWS account is touched. Needs the dev requirements (moto).
"""

import argparse
import json
import os
import pathlib
import sys
import tempfile

import boto3
from moto import mock_aws

from patrol.pipeline import INCREMENTAL, REPROCESS, SWEEP, Config, Pipeline
from patrol.schema import table_names, table_specs
from patrol.store import Store, from_ddb

STAGE = "local"
REGION = "ap-south-1"


def _isolate_from_real_aws(tmp: str) -> None:
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
        os.environ.pop(var, None)
    os.environ.update(AWS_ACCESS_KEY_ID="local", AWS_SECRET_ACCESS_KEY="local", AWS_DEFAULT_REGION=REGION,
                      AWS_CONFIG_FILE=os.path.join(tmp, "none"), AWS_SHARED_CREDENTIALS_FILE=os.path.join(tmp, "none"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mirror", required=True, type=pathlib.Path)
    ap.add_argument("--root", default="")
    ap.add_argument("--bucket", default="rdcm.s3")
    ap.add_argument("--mode", default=INCREMENTAL, choices=(INCREMENTAL, SWEEP, REPROCESS))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("patrol/_local/out"))
    args = ap.parse_args(argv)
    if args.root and not args.root.endswith("/"):
        args.root += "/"

    with tempfile.TemporaryDirectory() as tmp:
        _isolate_from_real_aws(tmp)
        with mock_aws():
            s3 = boto3.client("s3", region_name=REGION)
            s3.create_bucket(Bucket=args.bucket, CreateBucketConfiguration={"LocationConstraint": REGION})
            files = [p for p in args.mirror.rglob("*") if p.is_file() and not p.name.startswith(".")]
            for path in files:
                s3.upload_file(str(path), args.bucket, path.relative_to(args.mirror).as_posix())
            ddb = boto3.resource("dynamodb", region_name=REGION)
            for spec in table_specs(STAGE):
                ddb.create_table(**spec)

            result = Pipeline(s3, Store(ddb, STAGE), Config(stage=STAGE, bucket=args.bucket, root=args.root)).run(args.mode)

            args.out.mkdir(parents=True, exist_ok=True)
            for name, table in table_names(STAGE).items():
                items = from_ddb(ddb.Table(table).scan()["Items"])
                (args.out / f"{name}.json").write_text(json.dumps(items, indent=2, sort_keys=True, default=str))
    print(json.dumps({"loaded_files": len(files), **result}, indent=2))
    print(f"tables written to {args.out}/", file=sys.stderr)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
