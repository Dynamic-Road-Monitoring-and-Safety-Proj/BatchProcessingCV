"""AI Patrol ingest.

Turns what the phones upload to S3 (patrol clips and detections with JSON sidecars,
plus the append-only sensor CSV parts) into DynamoDB items that feed the dashboard.
Independent of the legacy GPU pipeline in ``src/``.
"""

PIPELINE_VERSION = "1"
