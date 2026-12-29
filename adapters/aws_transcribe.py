"""AWS Transcribe commercial API adapter (Georgian: ka-GE verified on live docs)."""

from __future__ import annotations

import os
import time
import uuid

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="aws_transcribe",
        display_name="AWS Transcribe (ka-GE)",
        family="aws-transcribe",
        kind="commercial_stub",
        repo_or_endpoint="https://transcribe.<region>.amazonaws.com",
        version="aws-transcribe-ka-GE",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="Georgian (ka-GE) confirmed for batch & streaming* on live AWS Transcribe docs. Requires AWS_TRANSCRIBE_S3_BUCKET for batch.",
        docs_url="https://docs.aws.amazon.com/transcribe/latest/dg/supported-languages.html",
        required_env_vars=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"],
    )

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")

    def transcribe(self, wav_path: str) -> str:
        import boto3
        import requests

        bucket = os.environ.get("AWS_TRANSCRIBE_S3_BUCKET")
        if not bucket:
            raise MissingEnvVarError("Set AWS_TRANSCRIBE_S3_BUCKET for AWS Transcribe batch jobs")
        region = os.environ["AWS_REGION"]
        s3 = boto3.client("s3", region_name=region)
        tr = boto3.client("transcribe", region_name=region)
        key = f"georgian-stt-bench/{uuid.uuid4().hex}_{os.path.basename(wav_path)}"
        job = f"ka-bench-{uuid.uuid4().hex[:16]}"
        s3.upload_file(wav_path, bucket, key)
        try:
            tr.start_transcription_job(
                TranscriptionJobName=job,
                LanguageCode="ka-GE",
                MediaFormat="wav",
                Media={"MediaFileUri": f"s3://{bucket}/{key}"},
            )
            while True:
                res = tr.get_transcription_job(TranscriptionJobName=job)["TranscriptionJob"]
                st = res["TranscriptionJobStatus"]
                if st == "COMPLETED":
                    uri = res["Transcript"]["TranscriptFileUri"]
                    body = requests.get(uri, timeout=60).json()
                    return body["results"]["transcripts"][0]["transcript"].strip()
                if st == "FAILED":
                    raise RuntimeError(res.get("FailureReason", "AWS Transcribe job failed"))
                time.sleep(2.0)
        finally:
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except Exception:
                pass
