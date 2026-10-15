#!/usr/bin/env python3
"""
Offline end-to-end run of the AI Patrol path on a local copy of S3.

Loads a mirror folder (laid out like the bucket: patrol/dt=..., csv/dt=...) into an
in-memory S3 + DynamoDB (moto), runs BatchProcessor with PIPELINE_MODES=patrol, then
prints what landed in each table. Nothing touches AWS.

    pip install moto
    python local_patrol_test.py --mirror /path/to/mirror --weights /path/to/weights [--city saini_majra]
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', required=True, help='folder containing patrol/ and csv/')
    ap.add_argument('--weights', required=True, help='folder with best_Pothole.pt and best_Congestion.pt')
    ap.add_argument('--city', default='testcity', help='city name used instead of geocoding')
    ap.add_argument('--out', default='', help='optional folder to save the annotated outputs')
    ap.add_argument('--runs', type=int, default=2, help='run twice to check nothing is redone')
    args = ap.parse_args()

    os.environ.update({
        'AWS_ACCESS_KEY_ID': 'testing', 'AWS_SECRET_ACCESS_KEY': 'testing', 'AWS_DEFAULT_REGION': 'ap-south-1',
        'AWS_REGION': 'ap-south-1', 'S3_BUCKET_NAME': 'rdcm.s3', 'USE_GPU': os.environ.get('USE_GPU', 'false'),
        'PIPELINE_MODES': 'patrol', 'ENABLE_GEOCODING': 'false',
        'VEHICLE_MODEL_PATH': os.path.join(args.weights, 'best_Congestion.pt'),
        'DAMAGE_MODEL_PATH': os.path.join(args.weights, os.environ.get('DAMAGE_MODEL_FILE', 'best_Pothole.pt')),
        'LOCAL_TMP_BASE': '/tmp/batch_processing_patrol_test',
    })
    os.environ.pop('AWS_PROFILE', None)

    from moto import mock_aws
    with mock_aws():
        import boto3
        s3 = boto3.client('s3', region_name='ap-south-1')
        s3.create_bucket(Bucket='rdcm.s3', CreateBucketConfiguration={'LocationConstraint': 'ap-south-1'})
        n = 0
        for p in Path(args.mirror).rglob('*'):
            if p.is_file() and (p.parts[len(Path(args.mirror).parts)] in ('patrol', 'csv')):
                s3.upload_file(str(p), 'rdcm.s3', str(p.relative_to(args.mirror)))
                n += 1
        print(f"Loaded {n} objects into the in-memory bucket")
        originals = {o['Key'] for o in s3.list_objects_v2(Bucket='rdcm.s3').get('Contents', [])}

        from src.main import BatchProcessor
        from src import patrol_processor
        patrol_processor.PatrolProcessor._city_for = lambda self, lat, lon, *rest: (args.city, 'Punjab')

        for i in range(args.runs):
            print(f"\n===== run {i + 1} =====")
            bp = BatchProcessor()
            stats = patrol_processor.PatrolProcessor(bp).run()
            print(json.dumps(stats, indent=1, sort_keys=True))

        ddb = boto3.resource('dynamodb', region_name='ap-south-1')
        print("\n===== tables =====")
        for t in sorted(ddb.meta.client.list_tables()['TableNames']):
            print(f"{t}: {len(ddb.Table(t).scan()['Items'])} items")

        keys = {o['Key'] for o in s3.list_objects_v2(Bucket='rdcm.s3').get('Contents', [])}
        missing = originals - keys
        new = sorted(keys - originals)
        print(f"\nOriginals still present: {len(originals) - len(missing)}/{len(originals)}")
        print(f"New objects: {len(new)} (all under processed/: {all(k.startswith('processed/') for k in new)})")
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            for k in new:
                s3.download_file('rdcm.s3', k, os.path.join(args.out, k.replace('/', '__')))
            dump = {t: ddb.Table(t).scan()['Items'] for t in ddb.meta.client.list_tables()['TableNames']}
            with open(os.path.join(args.out, 'tables.json'), 'w') as f:
                json.dump(dump, f, indent=1, default=str)
            print(f"Saved outputs to {args.out}")


if __name__ == '__main__':
    main()
