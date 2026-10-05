"""Manual processing trigger (Lambda Function URL, POST only).

The dashboard's "Process uploads" button calls this; it starts one sweep run of the ingest job on
ECS Fargate. There is no schedule. The URL is public like the rest of the API, so two guards keep it
cheap however often it is called:
- nothing is started while a run is in progress (an ECS task of this family, or a held run lease);
- at most one start per cooldown window, claimed atomically in ingest-state (scope "trigger").
"""

import json
import logging
import os
import time
from functools import lru_cache
from typing import Callable, Optional

import boto3
from botocore.exceptions import ClientError

from patrol.schema import table_names

log = logging.getLogger(__name__)


class Trigger:
    def __init__(self, ecs, dynamodb, stage: str, cluster: str, task_definition: str, task_family: str,
                 subnets: list, security_group: str, cooldown_s: int = 300, clock: Callable[[], float] = time.time):
        self.ecs = ecs
        self.state = dynamodb.Table(table_names(stage)["state"])
        self.cluster = cluster
        self.task_definition = task_definition
        self.task_family = task_family
        self.subnets = subnets
        self.security_group = security_group
        self.cooldown_ms = cooldown_s * 1000
        self.clock = clock

    def handle(self, event: dict) -> dict:
        method = ((event.get("requestContext") or {}).get("http") or {}).get("method", "").upper()
        if method != "POST":
            return _response(405, {"error": "use POST to start processing"})
        now = int(self.clock() * 1000)
        try:
            if self._running(now):
                return _response(409, {"status": "already_running", "now_ms": now})
            retry_after = self._claim_slot(now)
            if retry_after is not None:
                return _response(429, {"status": "cooldown", "retry_after_s": retry_after, "now_ms": now})
            try:
                task_id = self._start()
            except Exception:
                self._release_slot(now)  # a failed start must not lock the button for the cooldown
                raise
        except Exception:  # noqa: BLE001
            log.exception("trigger failed")
            return _response(500, {"error": "could not start processing"})
        log.info("started ingest task %s", task_id)
        return _response(202, {"status": "started", "task_id": task_id, "started_ms": now})

    def _running(self, now: int) -> bool:
        lease = self.state.get_item(Key={"scope": "lease"}).get("Item") or {}
        if int(lease.get("until_ms", 0)) > now:
            return True
        tasks = self.ecs.list_tasks(cluster=self.cluster, family=self.task_family, desiredStatus="RUNNING")
        return bool(tasks.get("taskArns"))

    def _claim_slot(self, now: int) -> Optional[int]:
        """None if this call may start a run, else seconds until the next start is allowed."""
        try:
            self.state.update_item(
                Key={"scope": "trigger"},
                UpdateExpression="SET #t = :now",
                ConditionExpression="attribute_not_exists(#t) OR #t <= :cutoff",
                ExpressionAttributeNames={"#t": "last_trigger_ms"},
                ExpressionAttributeValues={":now": now, ":cutoff": now - self.cooldown_ms},
            )
            return None
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise
        item = self.state.get_item(Key={"scope": "trigger"}).get("Item") or {}
        last = int(item.get("last_trigger_ms", now))
        return max(1, -(-(last + self.cooldown_ms - now) // 1000))

    def _release_slot(self, now: int) -> None:
        try:
            self.state.update_item(
                Key={"scope": "trigger"},
                UpdateExpression="REMOVE #t",
                ConditionExpression="#t = :now",
                ExpressionAttributeNames={"#t": "last_trigger_ms"},
                ExpressionAttributeValues={":now": now},
            )
        except ClientError:
            log.warning("could not release the trigger slot", exc_info=True)

    def _start(self) -> str:
        resp = self.ecs.run_task(
            cluster=self.cluster,
            taskDefinition=self.task_definition,
            launchType="FARGATE",
            count=1,
            startedBy="patrol-dashboard",
            networkConfiguration={"awsvpcConfiguration": {
                "subnets": self.subnets, "securityGroups": [self.security_group], "assignPublicIp": "ENABLED",
            }},
        )
        if resp.get("failures") or not resp.get("tasks"):
            raise RuntimeError(f"RunTask failed: {resp.get('failures')}")
        return resp["tasks"][0]["taskArn"].rsplit("/", 1)[-1]


def _response(code: int, body: dict) -> dict:
    return {"statusCode": code, "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
            "body": json.dumps(body, separators=(",", ":"))}


@lru_cache(maxsize=1)
def _default_trigger() -> Trigger:
    env = os.environ
    region = env.get("AWS_REGION", "ap-south-1")
    return Trigger(
        boto3.client("ecs", region_name=region),
        boto3.resource("dynamodb", region_name=region),
        stage=env["PATROL_STAGE"],
        cluster=env["CLUSTER"],
        task_definition=env["TASK_DEFINITION"],
        task_family=env["TASK_FAMILY"],
        subnets=env["SUBNETS"].split(","),
        security_group=env["SECURITY_GROUP"],
        cooldown_s=int(env.get("TRIGGER_COOLDOWN_S", "300")),
    )


def handler(event, context):
    return _default_trigger().handle(event)
