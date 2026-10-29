#!/usr/bin/env python3
"""
Recompute every AI Patrol table from the original uploads with the current pipeline code,
offline: nothing is written to AWS.

Use it after a change to the models or scoring rules, so rows written before the change are
redone exactly as a new run would do them (the stored hex rows cannot be re-derived from
their own averages when the change is in the detector).

    aws s3 sync s3://<bucket>/patrol/ <mirror>/patrol/
    aws s3 sync s3://<bucket>/csv/ <mirror>/csv/ --exclude "*" --include "dt=*"
    python tools/rebuild_from_uploads.py --mirror <mirror> --weights <dir> --out <out> [--profile rdcm]
    python tools/apply_rebuild.py --rebuild <out> [--profile rdcm]            # compare (dry run)

It reads the live tables once (read-only) to reuse each point's city and state, so nothing is
geocoded again, then loads the mirror into an in-memory S3 + DynamoDB (moto), runs
PatrolProcessor from scratch and saves:
    <out>/tables.json      every table, DynamoDB JSON (exact types)
    <out>/processed/...    the annotated clips / photos, at their bucket keys
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def live_city_lookup(profile, region, prefix):
    """{resolution: {h3 cell: (city, state)}} from the live patrol events and ride-quality cells."""
    import boto3
    import h3
    ddb = boto3.Session(profile_name=profile, region_name=region).resource('dynamodb')

    def scan(name):
        table, items, kwargs = ddb.Table(name), [], {}
        while True:
            resp = table.scan(**kwargs)
            items += resp.get('Items', [])
            if 'LastEvaluatedKey' not in resp:
                return items
            kwargs['ExclusiveStartKey'] = resp['LastEvaluatedKey']

    lookup = {}
    for e in scan(f'{prefix}patrol_events'):
        if e.get('lat') not in (None, '-') and e.get('city') not in (None, '-'):
            cell = h3.latlng_to_cell(float(e['lat']), float(e['lon']), 9)
            lookup.setdefault(9, {})[cell] = (e['city'], e.get('state') if e.get('state') != '-' else '')
    for c in scan(f'{prefix}coverage'):
        lat, lon = h3.cell_to_latlng(c['hex_id'])
        lookup.setdefault(8, {})[h3.latlng_to_cell(lat, lon, 8)] = (c['city'], c.get('state') or '')
    return lookup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mirror', required=True, help='folder containing patrol/ and csv/ like the bucket')
    ap.add_argument('--weights', required=True, help='folder with best_Congestion.pt and the damage model')
    ap.add_argument('--damage-model-file', default='rfdetr_best.pth')
    ap.add_argument('--out', required=True)
    ap.add_argument('--bucket', default='rdcm.s3')
    ap.add_argument('--profile', default=os.environ.get('AWS_PROFILE'))
    ap.add_argument('--region', default='ap-south-1')
    ap.add_argument('--prefix', default='road_')
    args = ap.parse_args()

    import h3
    lookup = live_city_lookup(args.profile, args.region, args.prefix)
    print(f"Cities from live tables: {', '.join(f'{len(v)} res-{k} cells' for k, v in sorted(lookup.items()))}")

    os.environ.update({
        'AWS_ACCESS_KEY_ID': 'testing', 'AWS_SECRET_ACCESS_KEY': 'testing', 'AWS_DEFAULT_REGION': args.region,
        'AWS_REGION': args.region, 'S3_BUCKET_NAME': args.bucket, 'USE_GPU': os.environ.get('USE_GPU', 'false'),
        'PIPELINE_MODES': 'patrol', 'ENABLE_GEOCODING': 'false', 'DYNAMODB_TABLE_PREFIX': args.prefix,
        'VEHICLE_MODEL_PATH': os.path.join(args.weights, 'best_Congestion.pt'),
        'DAMAGE_MODEL_PATH': os.path.join(args.weights, args.damage_model_file),
        'LOCAL_TMP_BASE': os.path.join(args.out, '_tmp'),
    })
    os.environ.pop('AWS_PROFILE', None)

    from moto import mock_aws
    with mock_aws():
        import boto3
        from boto3.dynamodb.types import TypeSerializer
        s3 = boto3.client('s3', region_name=args.region)
        s3.create_bucket(Bucket=args.bucket, CreateBucketConfiguration={'LocationConstraint': args.region})
        mirror = Path(args.mirror)
        n = 0
        for p in mirror.rglob('*'):
            if p.is_file() and p.relative_to(mirror).parts[0] in ('patrol', 'csv'):
                s3.upload_file(str(p), args.bucket, str(p.relative_to(mirror)))
                n += 1
        print(f"Loaded {n} objects into the in-memory bucket")

        from src.main import BatchProcessor
        from src import patrol_processor

        misses = Counter()

        def city_for(self, lat, lon, resolution=None):
            res = resolution or self.cfg.city_lookup_h3_resolution
            hit = lookup.get(res, {}).get(h3.latlng_to_cell(lat, lon, res))
            if hit:
                return hit
            # nearest known cell of either kind (a point the live run never had)
            for r in sorted(lookup, key=lambda r: abs(r - res)):
                for k in range(1, 3):
                    for cell in h3.grid_disk(h3.latlng_to_cell(lat, lon, r), k):
                        if cell in lookup[r]:
                            return lookup[r][cell]
            misses[res] += 1
            return self.cfg.default_city, ''

        patrol_processor.PatrolProcessor._city_for = city_for
        bp = BatchProcessor()
        stats = patrol_processor.PatrolProcessor(bp).run()
        print(json.dumps(stats, indent=1, sort_keys=True))
        if misses:
            print(f"Points with no known city (stored as '{bp.proc_config.default_city}'): {dict(misses)}")

        ddb = boto3.resource('dynamodb', region_name=args.region)
        ser = TypeSerializer()
        dump = {}
        for name in sorted(ddb.meta.client.list_tables()['TableNames']):
            table, items, kwargs = ddb.Table(name), [], {}
            while True:
                resp = table.scan(**kwargs)
                items += resp.get('Items', [])
                if 'LastEvaluatedKey' not in resp:
                    break
                kwargs['ExclusiveStartKey'] = resp['LastEvaluatedKey']
            dump[name] = [{k: ser.serialize(v) for k, v in it.items()} for it in items]
            print(f"{name}: {len(items)} items")
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, 'tables.json'), 'w') as f:
            json.dump(dump, f)

        saved = 0
        for page in s3.get_paginator('list_objects_v2').paginate(Bucket=args.bucket, Prefix='processed/'):
            for o in page.get('Contents', []):
                local = os.path.join(args.out, o['Key'])
                os.makedirs(os.path.dirname(local), exist_ok=True)
                s3.download_file(args.bucket, o['Key'], local)
                saved += 1
        print(f"Saved tables.json and {saved} annotated files to {args.out}")


if __name__ == '__main__':
    main()
