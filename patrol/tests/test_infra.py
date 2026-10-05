"""The CloudFormation template must match schema.py and keep its safety/cost properties."""

import pathlib

import yaml

from patrol.schema import QUARANTINE_TTL_ATTRIBUTE, table_specs

TEMPLATE = pathlib.Path(__file__).parents[1] / "infra" / "stack.yaml"


class _CfnLoader(yaml.SafeLoader):
    """Reads CloudFormation short-form tags (!Sub, !If, ...) as {"!Tag": value}."""


def _tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {f"!{suffix}": value}


_CfnLoader.add_multi_constructor("!", _tag)
CFN = yaml.load(TEMPLATE.read_text(), Loader=_CfnLoader)
RESOURCES = CFN["Resources"]


def _of_type(kind):
    return {name: r["Properties"] for name, r in RESOURCES.items() if r["Type"] == kind}


def _name(value, stage):
    return value["!Sub"].replace("${Stage}", stage) if isinstance(value, dict) else value


def _branch(value, prod: bool):
    """Pick the IsProd branch of an !If."""
    return value["!If"][1 if prod else 2] if isinstance(value, dict) and "!If" in value else value


def test_tables_match_schema_py():
    cfn = {_name(p["TableName"], "dev"): p for p in _of_type("AWS::DynamoDB::Table").values()}
    specs = {s["TableName"]: s for s in table_specs("dev")}
    assert set(cfn) == set(specs)
    for name, spec in specs.items():
        t = cfn[name]
        assert t["BillingMode"] == spec["BillingMode"] == "PAY_PER_REQUEST"
        assert t["KeySchema"] == spec["KeySchema"], name
        key = lambda a: a["AttributeName"]  # noqa: E731
        assert sorted(t["AttributeDefinitions"], key=key) == sorted(spec["AttributeDefinitions"], key=key), name
        gsis = lambda x: sorted(  # noqa: E731
            ({k: g[k] for k in ("IndexName", "KeySchema", "Projection")} for g in x.get("GlobalSecondaryIndexes", [])),
            key=lambda g: g["IndexName"])
        assert gsis(t) == gsis(spec), name
    assert cfn["patrol-dev-quarantine"]["TimeToLiveSpecification"] == {"AttributeName": QUARANTINE_TTL_ATTRIBUTE, "Enabled": True}


def test_job_role_never_writes_or_deletes_s3():
    statements = RESOURCES["TaskRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    actions = {a for s in statements for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
    assert {a for a in actions if a.startswith("s3:")} == {"s3:ListBucket", "s3:GetObject"}
    assert {a for a in actions if a.startswith("dynamodb:")} == {"dynamodb:GetItem", "dynamodb:UpdateItem", "dynamodb:Query", "dynamodb:Scan"}
    assert not any("*" == a or a.endswith(":*") for a in actions)


def test_prod_cannot_read_the_test_area():
    statements = {s["Sid"]: s for s in RESOURCES["TaskRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]}
    prefixes = statements["ListInScopePrefixes"]["Condition"]["StringLike"]["s3:prefix"]
    assert _branch(prefixes, prod=True) == ["patrol/*", "csv/*"]
    assert "_pipeline_test/*" in _branch(prefixes, prod=False)
    objects = _branch(statements["ReadInScopeObjects"]["Resource"], prod=True)
    assert not any("_pipeline_test" in o["!Sub"] for o in objects)


def test_api_role_is_read_only():
    statements = {s["Sid"]: s for s in RESOURCES["ApiRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]}
    assert set(statements["ReadOwnTables"]["Action"]) == {"dynamodb:GetItem", "dynamodb:Query", "dynamodb:Scan"}
    assert statements["SignMediaLinks"]["Action"] == "s3:GetObject"
    prod_media = _branch(statements["SignMediaLinks"]["Resource"], prod=True)
    assert [r["!Sub"] for r in prod_media] == ["arn:aws:s3:::${Bucket}/patrol/*"]  # media only, no CSVs, no test area


def test_api_url_is_get_only_with_restricted_origins():
    url = RESOURCES["ApiFunctionUrl"]["Properties"]
    assert url["AuthType"] == "NONE"  # public by decision; see the template comment
    assert url["Cors"]["AllowMethods"] == ["GET"] and url["Cors"]["AllowOrigins"] == {"!Ref": "AllowedOrigins"}
    assert "*" not in CFN["Parameters"]["AllowedOrigins"]["Default"]
    fn = RESOURCES["ApiFunction"]["Properties"]
    assert fn["Architectures"] == ["arm64"] and fn["MemorySize"] <= 512
    assert fn["ImageConfig"]["Command"] == ["patrol.api.handler.handler"]


def test_trigger_can_only_start_the_ingest_task():
    statements = {s["Sid"]: s for s in RESOURCES["TriggerRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]}
    assert set(statements) == {"RunIngestTask", "SeeRunningTasks", "PassTaskRoles", "CooldownAndLease"}
    assert statements["RunIngestTask"]["Action"] == "ecs:RunTask"
    assert statements["RunIngestTask"]["Resource"]["!Sub"].endswith("task-definition/patrol-${Stage}-sweep:*")
    assert statements["RunIngestTask"]["Condition"]["ArnEquals"]["ecs:cluster"] == {"!GetAtt": "Cluster.Arn"}
    assert set(statements["CooldownAndLease"]["Action"]) == {"dynamodb:GetItem", "dynamodb:UpdateItem"}
    assert statements["CooldownAndLease"]["Resource"] == {"!GetAtt": "IngestStateTable.Arn"}
    url = RESOURCES["TriggerFunctionUrl"]["Properties"]
    assert url["Cors"]["AllowMethods"] == ["POST"]
    assert RESOURCES["TriggerFunction"]["Properties"]["ImageConfig"]["Command"] == ["patrol.api.trigger.handler"]


def test_cost_and_safety_defaults():
    kinds = {r["Type"] for r in RESOURCES.values()}
    assert not kinds & {"AWS::Scheduler::Schedule", "AWS::Events::Rule"}  # runs start only from the trigger
    (cluster,) = _of_type("AWS::ECS::Cluster").values()
    assert {"Name": "containerInsights", "Value": "disabled"} in cluster["ClusterSettings"]
    for td in _of_type("AWS::ECS::TaskDefinition").values():
        assert td["RuntimePlatform"]["CpuArchitecture"] == "ARM64"
        env = {e["Name"]: e["Value"] for e in td["ContainerDefinitions"][0]["Environment"]}
        assert env["PATROL_STAGE"] == {"!Ref": "Stage"} and env["PATROL_MODE"] in ("incremental", "sweep")
    assert not kinds & {"AWS::EC2::NatGateway", "AWS::EC2::Instance", "AWS::ElasticLoadBalancingV2::LoadBalancer", "AWS::EC2::VPCEndpoint"}
    (sg,) = _of_type("AWS::EC2::SecurityGroup").values()
    assert "SecurityGroupIngress" not in sg


def test_lambda_functions_can_be_skipped_on_a_stages_first_deploy():
    # Lambda needs the image to exist; a new stage's repository is empty until the first push
    lambda_parts = {n for n, r in RESOURCES.items() if r["Type"].startswith("AWS::Lambda::")}
    assert lambda_parts == {"ApiFunction", "ApiFunctionUrl", "ApiUrlPermission", "TriggerFunction", "TriggerFunctionUrl", "TriggerUrlPermission"}
    assert all(RESOURCES[n].get("Condition") == "WithFunctions" for n in lambda_parts)
    assert all(CFN["Outputs"][o].get("Condition") == "WithFunctions" for o in ("ApiUrl", "TriggerUrl"))
