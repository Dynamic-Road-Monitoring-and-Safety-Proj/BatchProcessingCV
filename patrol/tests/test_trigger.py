import json

import pytest

from patrol.api.trigger import Trigger
from patrol.store import Store
from patrol.tests.conftest import STAGE


class FakeEcs:
    """Records RunTask calls; ListTasks returns whatever `running` holds."""

    def __init__(self, fail=False):
        self.started, self.running, self.fail = [], [], fail

    def list_tasks(self, cluster, family, desiredStatus):
        assert (cluster, family, desiredStatus) == ("patrol-test", "patrol-test-sweep", "RUNNING")
        return {"taskArns": list(self.running)}

    def run_task(self, **kwargs):
        if self.fail:
            return {"tasks": [], "failures": [{"reason": "RESOURCE:ENI"}]}
        self.started.append(kwargs)
        arn = f"arn:aws:ecs:ap-south-1:1:task/patrol-test/task{len(self.started)}"
        return {"tasks": [{"taskArn": arn}], "failures": []}


@pytest.fixture
def clock():
    return {"t": 1_790_000_000.0}


def make(ddb, ecs, clock):
    return Trigger(ecs, ddb, STAGE, cluster="patrol-test", task_definition="arn:td/patrol-test-sweep:3",
                   task_family="patrol-test-sweep", subnets=["s1", "s2"], security_group="sg1",
                   cooldown_s=300, clock=lambda: clock["t"])


def post(trigger, method="POST"):
    r = trigger.handle({"requestContext": {"http": {"method": method}}})
    return r["statusCode"], json.loads(r["body"])


def test_starts_one_sweep_task(ddb, clock):
    ecs = FakeEcs()
    code, body = post(make(ddb, ecs, clock))
    assert (code, body["status"], body["task_id"]) == (202, "started", "task1")
    (call,) = ecs.started
    assert call["taskDefinition"] == "arn:td/patrol-test-sweep:3" and call["launchType"] == "FARGATE"
    net = call["networkConfiguration"]["awsvpcConfiguration"]
    assert (net["subnets"], net["securityGroups"], net["assignPublicIp"]) == (["s1", "s2"], ["sg1"], "ENABLED")


def test_cooldown_between_starts(ddb, clock):
    ecs = FakeEcs()
    trigger = make(ddb, ecs, clock)
    assert post(trigger)[0] == 202
    clock["t"] += 60
    code, body = post(trigger)
    assert (code, body["status"], body["retry_after_s"]) == (429, "cooldown", 240)
    clock["t"] += 240
    assert post(trigger)[0] == 202
    assert len(ecs.started) == 2


def test_nothing_starts_while_a_run_is_in_progress(ddb, clock):
    ecs = FakeEcs()
    ecs.running = ["arn:task/x"]
    assert post(make(ddb, ecs, clock)) == (409, {"status": "already_running", "now_ms": 1_790_000_000_000})
    ecs.running = []
    Store(ddb, STAGE).acquire_lease("cli-run", now_ms=1_790_000_000_000, ttl_ms=600_000)  # e.g. a run started by hand
    assert post(make(ddb, ecs, clock))[0] == 409
    assert ecs.started == []


def test_failed_start_does_not_lock_the_button(ddb, clock):
    assert post(make(ddb, FakeEcs(fail=True), clock))[0] == 500
    ecs = FakeEcs()
    assert post(make(ddb, ecs, clock))[0] == 202 and len(ecs.started) == 1


def test_only_post(ddb, clock):
    ecs = FakeEcs()
    assert post(make(ddb, ecs, clock), method="GET")[0] == 405 and ecs.started == []
