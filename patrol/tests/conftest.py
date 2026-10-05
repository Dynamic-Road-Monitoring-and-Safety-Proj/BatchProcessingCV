import shutil
import subprocess

import boto3
import pytest
from moto import mock_aws

from patrol.schema import table_specs

REGION = "ap-south-1"
BUCKET = "rdcm.s3"
STAGE = "test"


@pytest.fixture
def aws(monkeypatch, tmp_path):
    """In-memory AWS (moto) with dummy credentials.

    The real profile and credential files are hidden, so nothing here can ever reach the real account.
    """
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    with mock_aws():
        yield


@pytest.fixture
def ddb(aws):
    resource = boto3.resource("dynamodb", region_name=REGION)
    for spec in table_specs(STAGE):
        resource.create_table(**spec)
    return resource


@pytest.fixture
def s3(aws):
    client = boto3.client("s3", region_name=REGION)
    client.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
    client.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
    return client


def _ffmpeg(tmp_path_factory, name, args):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("media") / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)
    return path.read_bytes()


@pytest.fixture(scope="session")
def real_mp4(tmp_path_factory):
    """A decodable clip shaped like the app's: 1280x720 H.264, 5 fps, 6 s (30 frames)."""
    return _ffmpeg(tmp_path_factory, "clip.mp4", [
        "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=5", "-t", "6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
    ])


@pytest.fixture(scope="session")
def real_jpg(tmp_path_factory):
    return _ffmpeg(tmp_path_factory, "frame.jpg", ["-f", "lavfi", "-i", "color=c=gray:s=1280x720", "-frames:v", "1"])
