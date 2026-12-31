import os
import boto3

from pathlib import Path
from uuid import uuid4
from io import BytesIO
from dotenv import load_dotenv
from botocore.config import Config
from botocore.exceptions import ClientError

load_dotenv()

BUCKET = os.getenv(
    "NEON_STORAGE_BUCKET",
    "aegisai-datasets"
)

ENDPOINT = (
    os.getenv("AWS_ENDPOINT_URL_S3")
    or os.getenv("AWS_ENDPOINT_URL")
)

REGION = (
    os.getenv("AWS_REGION")
    or os.getenv("AWS_DEFAULT_REGION")
)

if not ENDPOINT:
    raise RuntimeError("Storage endpoint is missing")

s3 = boto3.client(
    "s3",
    endpoint_url=ENDPOINT,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=REGION,
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required"
    )
)


# Upload dataset
def upload_file(
    content: bytes,
    filename: str,
    user_id: int,
    content_type: str = "application/octet-stream"
) -> str:

    extension = Path(filename).suffix.lower()

    if extension not in {".csv", ".xlsx", ".xls"}:
        raise ValueError("Unsupported dataset format")

    key = f"users/{user_id}/{uuid4().hex}{extension}"

    s3.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=content,
        ContentType=content_type
    )

    return key


# Download dataset
def download_file(key: str) -> bytes:

    response = s3.get_object(
        Bucket=BUCKET,
        Key=key
    )

    body = response["Body"]

    try:
        return body.read()
    finally:
        body.close()


# Load dataset into memory
def get_file_stream(key: str) -> BytesIO:

    return BytesIO(download_file(key))


# Delete dataset
def delete_file(key: str) -> None:

    s3.delete_object(
        Bucket=BUCKET,
        Key=key
    )


# Check whether file exists
def file_exists(key: str) -> bool:

    try:
        s3.head_object(
            Bucket=BUCKET,
            Key=key
        )

        return True

    except ClientError as error:

        code = error.response["Error"]["Code"]

        if code in {"404", "NoSuchKey", "NotFound"}:
            return False

        raise