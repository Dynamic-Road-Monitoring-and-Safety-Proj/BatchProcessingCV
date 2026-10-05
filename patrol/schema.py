"""DynamoDB tables for one stage (dev | prod). The Phase 2 CloudFormation template must mirror this.

events       PK pk="<device>#<dt>"  SK sk="<timestamp_ms:013d>#<event_id>"   one item per clip/detection
             GSI ByDay: PK dt, SK timestamp_ms                                all devices for a day
device-day   PK device, SK dt                                                 KPI cards, trends
devices      PK device                                                        fleet view
ingest-state PK scope ("checkpoint" | "lease")                                cron watermark + run lock
quarantine   PK s3_key (object key, or a CSV day prefix)                      data-quality panel (TTL expires_at)

All tables are on-demand (PAY_PER_REQUEST): no idle cost.
"""

BY_DAY_INDEX = "ByDay"


def table_names(stage: str) -> dict:
    p = f"patrol-{stage}-"
    return {
        "events": p + "events",
        "device_day": p + "device-day",
        "devices": p + "devices",
        "state": p + "ingest-state",
        "quarantine": p + "quarantine",
    }


def _table(name: str, keys: list, extra_attrs: tuple = (), **kwargs) -> dict:
    attrs = {a: t for a, t, _ in keys}
    attrs.update(dict(extra_attrs))
    return {
        "TableName": name,
        "BillingMode": "PAY_PER_REQUEST",
        "KeySchema": [{"AttributeName": a, "KeyType": k} for a, _, k in keys],
        "AttributeDefinitions": [{"AttributeName": a, "AttributeType": t} for a, t in attrs.items()],
        **kwargs,
    }


def table_specs(stage: str) -> list:
    """create_table() arguments for every table of a stage."""
    n = table_names(stage)
    return [
        _table(
            n["events"],
            [("pk", "S", "HASH"), ("sk", "S", "RANGE")],
            extra_attrs=(("dt", "S"), ("timestamp_ms", "N")),
            GlobalSecondaryIndexes=[{
                "IndexName": BY_DAY_INDEX,
                "KeySchema": [{"AttributeName": "dt", "KeyType": "HASH"}, {"AttributeName": "timestamp_ms", "KeyType": "RANGE"}],
                "Projection": {"ProjectionType": "ALL"},
            }],
        ),
        _table(n["device_day"], [("device", "S", "HASH"), ("dt", "S", "RANGE")]),
        _table(n["devices"], [("device", "S", "HASH")]),
        _table(n["state"], [("scope", "S", "HASH")]),
        _table(n["quarantine"], [("s3_key", "S", "HASH")]),
    ]


QUARANTINE_TTL_ATTRIBUTE = "expires_at"
