"""
Re-score the hexagon rows already in DynamoDB with the current scoring rules
(src/processing/road_scores.py, SensorAnalyzer.calculate_ride_comfort_score), so rows written
before a scoring fix match rows written after it. Raw measurements are left as they are.

    python tools/rescore_hex_tables.py                 # dry run: prints what would change
    python tools/rescore_hex_tables.py --apply         # backs up every table it reads, then writes

Fields it sets (it never deletes a row or an attribute):
    road_<city>_damage      damage_severity_score, prophet_classification, derived_metrics.ride_comfort_score
    road_<city>_congestion  congestion_level, vehicle_detailed (one spelling per class, vehicles per frame),
                            velocity_events, peak_hour_events
    road_coverage           ride_comfort_score, days.<device#date>.ride_comfort_score

Severity of a cell = the per-visit average: damage objects = (total_potholes + total_cracks) / event_count,
with the cell's averaged damage area and frequency. Running it twice changes nothing the second time.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import boto3
from boto3.dynamodb.types import TypeSerializer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.processing_config import ProcessingConfig
from src.processing.road_scores import (damage_severity, damage_class, congestion_level,
                                        normalize_vehicle_counts)
from src.processing.sensor_analyzer import SensorAnalyzer


def num(v, default=0.0):
    return float(v) if v is not None else default


def dec(v, places=4):
    return Decimal(str(round(float(v), places)))


def scan(table):
    items, kwargs = [], {}
    while True:
        resp = table.scan(**kwargs)
        items.extend(resp.get('Items', []))
        if 'LastEvaluatedKey' not in resp:
            return items
        kwargs['ExclusiveStartKey'] = resp['LastEvaluatedKey']


def comfort(analyzer, m):
    return analyzer.calculate_ride_comfort_score({k: num(m.get(k)) for k in ('roughness_index', 'spike_index',
                                                                              'jerk_magnitude')})


def rescore_damage(item, analyzer):
    n = max(int(num(item.get('event_count'), 1)), 1)
    objects = (num(item.get('total_potholes')) + num(item.get('total_cracks'))) / n
    severity = damage_severity(objects, num(item.get('road_damage_area_avg')), num(item.get('damage_frequency')))
    sets = {'damage_severity_score': dec(severity, 2), 'prophet_classification': damage_class(severity)}
    if isinstance(item.get('derived_metrics'), dict):
        sets['derived_metrics.ride_comfort_score'] = dec(comfort(analyzer, item['derived_metrics']), 2)
    return sets


def rescore_congestion(item):
    n = max(int(num(item.get('event_count'), 1)), 1)
    velocity = item.get('velocity_avg')
    density = num(item.get('traffic_density'))
    detailed = {k: v for k, v in normalize_vehicle_counts(
        {k: num(v) for k, v in (item.get('vehicle_detailed') or {}).items()}).items()}
    total = sum(detailed.values())
    per_frame = num(item.get('vehicle_count_avg'))
    if total > 0 and abs(total - per_frame) > 0.01:
        # Older rows: detections summed over frames -> scale to vehicles per frame
        detailed = {k: v * per_frame / total for k, v in detailed.items()}
    sets = {
        'congestion_level': congestion_level(num(velocity) if velocity is not None else None, density,
                                             num(item.get('peak_vehicle_count'))),
        'vehicle_detailed': {k: dec(v, 3) for k, v in sorted(detailed.items())},
        'velocity_events': item.get('velocity_events', n if velocity is not None else 0),
        'peak_hour_events': item.get('peak_hour_events', n if item.get('peak_hour_flag') else 0),
    }
    return sets


def rescore_coverage(item, analyzer):
    days = item.get('days') or {}
    if not days:
        return {'ride_comfort_score': dec(comfort(analyzer, item), 2)}
    sets, total, acc = {}, 0.0, 0.0
    for key, d in days.items():
        c = comfort(analyzer, d)
        sets[('days', key, 'ride_comfort_score')] = dec(c, 4)
        w = num(d.get('samples'), 1.0)
        total += w
        acc += c * w
    sets['ride_comfort_score'] = dec(acc / (total or 1.0), 2)
    return sets


def changed(item, sets):
    out = {}
    for path, value in sets.items():
        cur = item
        for part in (path if isinstance(path, tuple) else path.split('.')):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur != value:
            out[path] = (cur, value)
    return out


def apply(table, key, sets):
    names, values, parts = {}, {}, []
    for i, (path, value) in enumerate(sets.items()):
        segs = path if isinstance(path, tuple) else tuple(path.split('.'))
        expr = []
        for j, seg in enumerate(segs):
            names[f'#p{i}_{j}'] = seg
            expr.append(f'#p{i}_{j}')
        values[f':v{i}'] = value
        parts.append(f"{'.'.join(expr)} = :v{i}")
    table.update_item(Key=key, UpdateExpression='SET ' + ', '.join(parts), ExpressionAttributeNames=names,
                      ExpressionAttributeValues=values, ConditionExpression='attribute_exists(hex_id)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profile', default=os.environ.get('AWS_PROFILE'))
    ap.add_argument('--region', default=os.environ.get('AWS_REGION', 'ap-south-1'))
    ap.add_argument('--prefix', default='road_')
    ap.add_argument('--apply', action='store_true', help='write the changes (default: dry run)')
    ap.add_argument('--backup-dir', default='rescore_backups')
    args = ap.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    ddb, client = session.resource('dynamodb'), session.client('dynamodb')
    analyzer = SensorAnalyzer(ProcessingConfig())

    names = []
    for page in client.get_paginator('list_tables').paginate():
        names += page['TableNames']
    targets = [n for n in names if n.startswith(args.prefix) and (
        n.endswith('_damage') or n.endswith('_congestion') or n == f'{args.prefix}coverage')]

    backup = {}
    plan = []
    for name in sorted(targets):
        table = ddb.Table(name)
        items = scan(table)
        backup[name] = items
        for item in items:
            if name.endswith('_damage'):
                sets = rescore_damage(item, analyzer)
            elif name.endswith('_congestion'):
                sets = rescore_congestion(item)
            else:
                sets = rescore_coverage(item, analyzer)
            diff = changed(item, sets)
            if diff:
                plan.append((name, table, item['hex_id'], {p: v for p, (_, v) in diff.items()}, diff))

    by_table = {}
    for name, _, _, _, diff in plan:
        by_table[name] = by_table.get(name, 0) + 1
    print(f"{len(plan)} rows to update in {len(by_table)} tables")
    for name, count in sorted(by_table.items()):
        print(f"  {name}: {count}")
    for name, _, hex_id, _, diff in plan[:12]:
        shown = {('.'.join(p) if isinstance(p, tuple) else p): f"{old} -> {new}" for p, (old, new) in diff.items()
                 if not isinstance(new, dict)}
        print(f"  e.g. {name} {hex_id}: {shown}")

    if not args.apply:
        print("Dry run: nothing written. Re-run with --apply to write.")
        return

    os.makedirs(args.backup_dir, exist_ok=True)
    path = os.path.join(args.backup_dir, f"hex_tables_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json")
    ser = TypeSerializer()
    with open(path, 'w') as f:
        # DynamoDB JSON: each row can be restored exactly with client.put_item(TableName=..., Item=row)
        json.dump({n: [{k: ser.serialize(v) for k, v in it.items()} for it in rows] for n, rows in backup.items()}, f)
    print(f"Backup of {sum(len(v) for v in backup.values())} rows written to {path}")

    for name, table, hex_id, sets, _ in plan:
        apply(table, {'hex_id': hex_id}, sets)
    print(f"Updated {len(plan)} rows")


if __name__ == '__main__':
    main()
