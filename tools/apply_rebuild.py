#!/usr/bin/env python3
"""
Compare a rebuild (tools/rebuild_from_uploads.py) with the live tables and, with --apply, write it.

    python tools/apply_rebuild.py --rebuild <out> [--profile rdcm]                    # dry run: what would change
    python tools/apply_rebuild.py --rebuild <out> --apply [--upload-media]           # backup, then write

--apply first saves every live table it touches as DynamoDB JSON (any row can be put back
exactly with put_item), then puts the rebuilt rows that differ. Kept from the live rows: road
names found by the data Lambda and last_corporation_visit. Live rows the rebuild no longer
produces are listed, not removed; with --remove-moved, hex rows whose same cell the rebuild
files under another city (stored under an older city lookup, so shown twice) are removed after
the backup. --upload-media also uploads the rebuilt annotated clips / photos, only under
processed/ (originals are never touched).
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import boto3
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer

KEYS = {
    'patrol_events': ('device_day', 'event_sk'),
    'device_days': ('device_id', 'date'),
    'processed_videos': ('device_id', 'video_key'),
}
VOLATILE = {'processed_at', 'last_updated', 'last_processed', 'ttl', 'source_modified'}


def kind_of(name, prefix):
    rest = name[len(prefix):]
    if rest in KEYS or rest == 'coverage':
        return rest
    if rest.endswith('_damage'):
        return 'damage'
    if rest.endswith('_congestion'):
        return 'congestion'
    return None


def key_of(kind, item):
    return tuple(item[k] for k in KEYS.get(kind, ('hex_id',)))


def scan(table):
    items, kwargs = [], {}
    while True:
        resp = table.scan(**kwargs)
        items += resp.get('Items', [])
        if 'LastEvaluatedKey' not in resp:
            return items
        kwargs['ExclusiveStartKey'] = resp['LastEvaluatedKey']


def same(a, b):
    strip = lambda d: {k: v for k, v in d.items() if k not in VOLATILE}
    return strip(a) == strip(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rebuild', required=True, help='folder written by rebuild_from_uploads.py')
    ap.add_argument('--profile', default=os.environ.get('AWS_PROFILE'))
    ap.add_argument('--region', default='ap-south-1')
    ap.add_argument('--prefix', default='road_')
    ap.add_argument('--bucket', default='rdcm.s3')
    ap.add_argument('--backup-dir', default='rescore_backups')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--upload-media', action='store_true')
    ap.add_argument('--remove-moved', action='store_true',
                    help='remove hex rows whose cell the rebuild files under another city')
    args = ap.parse_args()

    des, ser = TypeDeserializer(), TypeSerializer()
    with open(os.path.join(args.rebuild, 'tables.json')) as f:
        rebuilt = {n: [{k: des.deserialize(v) for k, v in it.items()} for it in rows] for n, rows in json.load(f).items()}

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    ddb = session.resource('dynamodb')
    live_names = []
    for page in session.client('dynamodb').get_paginator('list_tables').paginate():
        live_names += page['TableNames']

    names = sorted({n for n in list(rebuilt) + live_names if n.startswith(args.prefix) and kind_of(n, args.prefix)})
    rebuilt_cells = {(kind_of(n, args.prefix), it['hex_id']) for n, rows in rebuilt.items()
                     if kind_of(n, args.prefix) in ('damage', 'congestion') for it in rows}
    live, plan, stale, labels = {}, [], {}, Counter()
    for name in names:
        kind = kind_of(name, args.prefix)
        live[name] = scan(ddb.Table(name)) if name in live_names else []
        old = {key_of(kind, it): it for it in live[name]}
        new = {key_of(kind, it): it for it in rebuilt.get(name, [])}
        for k, item in new.items():
            prev = old.get(k)
            if prev and kind == 'congestion' and str(prev.get('road_name', '')).strip().lower() not in ('', 'unknown'):
                item['road_name'] = prev['road_name']
            if prev and kind == 'damage' and prev.get('last_corporation_visit'):
                item['last_corporation_visit'] = prev['last_corporation_visit']
            if prev is None or not same(prev, item):
                plan.append((name, 'new' if prev is None else 'changed', item))
        # Rows the rebuild did not produce (for checkpoints only the AI Patrol ones, not legacy videos)
        gone = [k for k in old if k not in new and
                (kind != 'processed_videos' or str(k[1]).startswith(('patrol#', 'csv#')))]
        if gone:
            stale[name] = gone
        if kind == 'damage':
            labels.update(('damage', 'before', i.get('prophet_classification')) for i in live[name])
            labels.update(('damage', 'after', i.get('prophet_classification')) for i in new.values())
        if kind == 'congestion':
            labels.update(('traffic', 'before', i.get('congestion_level')) for i in live[name])
            labels.update(('traffic', 'after', i.get('congestion_level')) for i in new.values())
        if kind == 'coverage':
            labels.update(('ride', 'after', i.get('bumpiness_level')) for i in new.values())

    summary = Counter((n, what) for n, what, _ in plan)
    print(f"{len(plan)} rows to write")
    for (n, what), c in sorted(summary.items()):
        print(f"  {n}: {c} {what}")
    for group in ('damage', 'traffic', 'ride'):
        for when in ('before', 'after'):
            row = {lab: c for (g, w, lab), c in labels.items() if g == group and w == when}
            if row:
                print(f"  {group} {when}: {dict(sorted(row.items(), key=lambda x: str(x[0])))}")
    # Only AI Patrol rows: rows from the legacy dashcam path (videos/...) are not rebuilt from uploads
    legacy = {(n, key_of(kind_of(n, args.prefix), it)) for n in stale for it in live[n]
              if any('/videos/' in str(v) for v in it.get('last_5_videos') or [])}
    moved = [(n, k) for n, keys in stale.items() for k in keys
             if (kind_of(n, args.prefix), k[0]) in rebuilt_cells and (n, k) not in legacy]
    for n, keys in stale.items():
        m = sum(1 for nn, _ in moved if nn == n)
        print(f"  not produced by the rebuild: {n}: {len(keys)} ({m} filed under another city)  e.g. {keys[:3]}")

    if not args.apply:
        print("Dry run: nothing written. Re-run with --apply to write.")
        return

    os.makedirs(args.backup_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = os.path.join(args.backup_dir, f'rebuild_backup_{stamp}.json')
    touched = sorted({n for n, _, _ in plan} | ({n for n, _ in moved} if args.remove_moved else set()))
    with open(path, 'w') as f:
        json.dump({n: [{k: ser.serialize(v) for k, v in it.items()} for it in live[n]] for n in touched}, f)
    print(f"Backup of {sum(len(live[n]) for n in touched)} rows in {len(touched)} tables written to {path}")

    for name in touched:
        with ddb.Table(name).batch_writer() as bw:
            for n, _, item in plan:
                if n == name:
                    bw.put_item(Item=item)
    print(f"Wrote {len(plan)} rows")

    if args.remove_moved:
        for name, key in moved:
            ddb.Table(name).delete_item(Key={'hex_id': key[0]})
        print(f"Removed {len(moved)} rows filed under another city (kept in the backup)")

    if args.upload_media:
        s3 = session.client('s3')
        root = os.path.join(args.rebuild, 'processed')
        sent = 0
        for d, _, files in os.walk(root):
            for fn in files:
                local = os.path.join(d, fn)
                key = os.path.relpath(local, args.rebuild).replace(os.sep, '/')
                if not key.startswith('processed/'):
                    raise RuntimeError(f'refusing to upload outside processed/: {key}')
                s3.upload_file(local, args.bucket, key)
                sent += 1
        print(f"Uploaded {sent} annotated files under processed/")


if __name__ == '__main__':
    main()
