"""
batch_lambda: starts one batch run on the existing GPU instance (batchAMIF).

The instance runs the pipeline at boot (aws/batch_instance/patrol-batch.service ->
run_patrol_batch.sh) and shuts itself down when it finishes, so a run costs only
the minutes it takes.

Called by:
- the dashboard's "Process uploads" button through the Function URL
    GET  -> status: instance state, last start, cooldown, last run summary
    POST -> start a run
- (optionally) the EventBridge schedule rdcm-nightly-batch, which stays disabled

Because the Function URL is public, a start is refused while the instance is not
fully stopped and within COOLDOWN_MINUTES of the previous start. CORS is set on the
Function URL itself, not here.
"""

import json
import os
from datetime import datetime, timezone

import boto3

INSTANCE_ID = os.environ.get('BATCH_INSTANCE_ID', 'i-032521abfa3187bfa')
COOLDOWN_MINUTES = int(os.environ.get('COOLDOWN_MINUTES', '30'))
RUNS_TABLE = os.environ.get('RUNS_TABLE', 'road_processed_videos')
LAST_START_TAG = 'LastBatchStart'

ec2 = boto3.client('ec2')
dynamodb = boto3.resource('dynamodb')


def _instance():
    resp = ec2.describe_instances(InstanceIds=[INSTANCE_ID])
    inst = resp['Reservations'][0]['Instances'][0]
    tags = {t['Key']: t['Value'] for t in inst.get('Tags', [])}
    return inst['State']['Name'], tags.get(LAST_START_TAG)


def _last_run():
    """Summary the pipeline writes when it finishes (device_id='_pipeline', video_key='last_run')."""
    try:
        item = dynamodb.Table(RUNS_TABLE).get_item(
            Key={'device_id': '_pipeline', 'video_key': 'last_run'}).get('Item')
    except Exception as e:
        print(f"last run lookup failed: {e}")
        return None
    if not item:
        return None
    return json.loads(json.dumps(item, default=lambda d: float(d) if d % 1 else int(d)))


def _status():
    state, last_start = _instance()
    cooldown_s = 0
    if last_start:
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(last_start)).total_seconds()
        cooldown_s = max(0, int(COOLDOWN_MINUTES * 60 - elapsed))
    return {
        'state': state,                      # stopped | pending | running | stopping | ...
        'running': state != 'stopped',
        'last_start': last_start,
        'cooldown_seconds': cooldown_s,
        'can_start': state == 'stopped' and cooldown_s == 0,
        'last_run': _last_run(),
    }


def _start():
    status = _status()
    if status['state'] != 'stopped':
        return 409, {**status, 'error': f"A run is already in progress (instance is {status['state']})."}
    if status['cooldown_seconds'] > 0:
        return 429, {**status, 'error': f"Please wait {status['cooldown_seconds'] // 60 + 1} min before starting another run."}
    now = datetime.now(timezone.utc).isoformat()
    ec2.create_tags(Resources=[INSTANCE_ID], Tags=[{'Key': LAST_START_TAG, 'Value': now}])
    ec2.start_instances(InstanceIds=[INSTANCE_ID])
    print(f"Started batch run on {INSTANCE_ID} at {now}")
    return 202, {**status, 'state': 'pending', 'running': True, 'last_start': now,
                 'cooldown_seconds': COOLDOWN_MINUTES * 60, 'can_start': False, 'message': 'Run started'}


def _response(code, body):
    return {'statusCode': code, 'headers': {'Content-Type': 'application/json', 'Cache-Control': 'no-store'},
            'body': json.dumps(body)}


def lambda_handler(event, context):
    http = (event or {}).get('requestContext', {}).get('http')
    try:
        if http is None:
            # EventBridge / console test: just start a run
            code, body = _start()
            return body
        method = http.get('method', 'GET')
        if method == 'POST':
            return _response(*_start())
        if method == 'GET':
            return _response(200, _status())
        return _response(405, {'error': 'Use GET for status or POST to start a run'})
    except Exception as e:
        print(f"batch_lambda error: {e}")
        return _response(500, {'error': 'Internal error'})
