"""Command-line entry point: python -m patrol.run --stage dev [--mode sweep] [--root _pipeline_test/x/] ...

Every option can also come from the environment (PATROL_STAGE, PATROL_MODE, PATROL_ROOT,
PATROL_BUCKET, AWS_REGION) so the container started by the trigger needs no arguments.
Exit code: 0 = ok or skipped (another run active), 1 = some objects failed or the run crashed.
"""

import argparse
import json
import logging
import os
import sys

import boto3
from botocore.config import Config as BotoConfig

from .pipeline import INCREMENTAL, REPROCESS, SWEEP, Config, Pipeline
from .store import Store

log = logging.getLogger("patrol")


def parse_args(argv=None) -> argparse.Namespace:
    env = os.environ.get
    ap = argparse.ArgumentParser(prog="python -m patrol.run", description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default=env("PATROL_STAGE"), help="table set: dev | prod")
    ap.add_argument("--mode", default=env("PATROL_MODE", INCREMENTAL), choices=(INCREMENTAL, SWEEP, REPROCESS))
    ap.add_argument("--root", default=env("PATROL_ROOT", ""), help="key prefix, e.g. _pipeline_test/e2e-1790862971/")
    ap.add_argument("--bucket", default=env("PATROL_BUCKET", "rdcm.s3"))
    ap.add_argument("--region", default=env("AWS_REGION", "ap-south-1"))
    ap.add_argument("--device", help="only this device (32 hex)")
    ap.add_argument("--dt", help="only this capture day (yyyy-MM-dd)")
    ap.add_argument("--dry-run", action="store_true", help="read everything, write nothing")
    ap.add_argument("--log-level", default=env("PATROL_LOG_LEVEL", "INFO"))
    args = ap.parse_args(argv)
    if not args.stage:
        ap.error("--stage (or PATROL_STAGE) is required")
    if args.root and not args.root.endswith("/"):
        args.root += "/"
    if args.stage == "prod" and args.root:
        ap.error("test roots are never processed into the prod tables")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)
    boto = BotoConfig(region_name=args.region, retries={"mode": "standard", "max_attempts": 5})
    s3 = boto3.client("s3", config=boto)
    store = Store(boto3.resource("dynamodb", config=boto), args.stage, dry_run=args.dry_run)
    cfg = Config(stage=args.stage, bucket=args.bucket, root=args.root)
    try:
        result = Pipeline(s3, store, cfg).run(args.mode, device=args.device, dt=args.dt)
    except Exception:
        log.exception("run crashed")
        print(json.dumps({"event": "patrol_run", "stage": args.stage, "status": "crashed"}), flush=True)
        return 1
    print(json.dumps({"event": "patrol_run", "stage": args.stage, "root": args.root, "dry_run": args.dry_run, **result}), flush=True)
    return 0 if result["status"] in ("ok", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
