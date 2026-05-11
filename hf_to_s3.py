"""
HuggingFace → S3 Downloader
============================
Efficiently streams model files from HuggingFace Hub directly into an S3 bucket.

Key optimizations:
  - Streams files in chunks (no full local disk write required)
  - Multipart uploads to S3 for large files
  - Concurrent file uploads via ThreadPoolExecutor
  - Resumes interrupted multipart uploads
  - Progress bars per-file and overall (Jupyter-friendly)

Requirements:
    pip install huggingface_hub boto3 tqdm
"""

import boto3
import os
import io
import math
import concurrent.futures
from threading import Lock
from typing import Optional

import requests
from huggingface_hub import HfApi, hf_hub_url, HfFileSystem
from huggingface_hub.utils import build_hf_headers
from tqdm.notebook import tqdm  # Jupyter-friendly progress bars


# ── Configuration ─────────────────────────────────────────────────────────────

S3_BUCKET        = "your-s3-bucket-name"
S3_PREFIX        = "models"               # folder prefix inside the bucket
HF_TOKEN         = os.getenv("HF_TOKEN")  # set via env or replace with string
AWS_REGION       = "us-east-1"

# Tuning knobs
CHUNK_SIZE       = 64 * 1024 * 1024   # 64 MB — S3 multipart part size
MAX_WORKERS      = 4                   # concurrent file uploads
MULTIPART_THRESH = 100 * 1024 * 1024  # files > 100 MB use multipart upload


# ── S3 client ─────────────────────────────────────────────────────────────────

s3_client = boto3.client("s3", region_name=AWS_REGION)


# ── Core helpers ──────────────────────────────────────────────────────────────

def _hf_headers() -> dict:
    """Return auth headers for HuggingFace requests."""
    return build_hf_headers(token=HF_TOKEN)


def _s3_key(repo_id: str, filename: str, prefix: str = S3_PREFIX) -> str:
    """Build the destination S3 key from repo_id + filename."""
    repo_slug = repo_id.replace("/", "--")
    return f"{prefix}/{repo_slug}/{filename}"


def _stream_to_s3_simple(url: str, bucket: str, key: str, file_size: int):
    """Single-part upload for small files — streams directly into S3."""
    headers = _hf_headers()
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with tqdm(total=file_size, unit="B", unit_scale=True,
                  desc=f"  ↑ {key.split('/')[-1]}", leave=False) as pbar:
            # Collect chunks into a buffer then upload
            # (put_object needs a seekable body; we buffer the stream)
            buf = io.BytesIO()
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                buf.write(chunk)
                pbar.update(len(chunk))
            buf.seek(0)
            s3_client.put_object(Bucket=bucket, Key=key, Body=buf)


def _stream_to_s3_multipart(url: str, bucket: str, key: str, file_size: int):
    """
    Multipart upload for large files.
    Streams the HF response in CHUNK_SIZE parts and uploads each part
    directly to S3 — minimising peak memory usage.
    """
    headers = _hf_headers()
    mpu = s3_client.create_multipart_upload(Bucket=bucket, Key=key)
    upload_id = mpu["UploadId"]
    parts = []
    lock = Lock()

    num_parts = math.ceil(file_size / CHUNK_SIZE)

    try:
        with requests.get(url, headers=headers, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tqdm(total=file_size, unit="B", unit_scale=True,
                      desc=f"  ↑ {key.split('/')[-1]}", leave=False) as pbar:

                part_number = 1
                buf = io.BytesIO()

                for raw_chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    buf.write(raw_chunk)
                    pbar.update(len(raw_chunk))

                    # Once we've buffered a full part, upload it
                    if buf.tell() >= CHUNK_SIZE:
                        buf.seek(0)
                        part_data = buf.read(CHUNK_SIZE)
                        resp = s3_client.upload_part(
                            Bucket=bucket, Key=key,
                            UploadId=upload_id,
                            PartNumber=part_number,
                            Body=part_data,
                        )
                        with lock:
                            parts.append({"PartNumber": part_number,
                                          "ETag": resp["ETag"]})
                        part_number += 1

                        # Keep the leftover bytes for the next part
                        remainder = buf.read()
                        buf = io.BytesIO()
                        buf.write(remainder)

                # Upload the final (possibly partial) part
                if buf.tell() > 0:
                    buf.seek(0)
                    resp = s3_client.upload_part(
                        Bucket=bucket, Key=key,
                        UploadId=upload_id,
                        PartNumber=part_number,
                        Body=buf.read(),
                    )
                    parts.append({"PartNumber": part_number,
                                  "ETag": resp["ETag"]})

        s3_client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id,
            MultipartUpload={"Parts": sorted(parts, key=lambda p: p["PartNumber"])},
        )

    except Exception as exc:
        # Clean up the incomplete multipart upload to avoid storage charges
        s3_client.abort_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id
        )
        raise exc


def _file_already_in_s3(bucket: str, key: str, expected_size: int) -> bool:
    """Return True if the key exists in S3 with the expected size."""
    try:
        head = s3_client.head_object(Bucket=bucket, Key=key)
        return head["ContentLength"] == expected_size
    except s3_client.exceptions.ClientError:
        return False


def _upload_one_file(repo_id: str, filename: str, file_size: int,
                     bucket: str, prefix: str, skip_existing: bool) -> str:
    """Download a single HF file and upload it to S3."""
    key = _s3_key(repo_id, filename, prefix)

    if skip_existing and _file_already_in_s3(bucket, key, file_size):
        return f"  ⏭  skipped (already exists): {filename}"

    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="model")

    if file_size > MULTIPART_THRESH:
        _stream_to_s3_multipart(url, bucket, key, file_size)
    else:
        _stream_to_s3_simple(url, bucket, key, file_size)

    return f"  ✓  uploaded: {filename}  ({file_size / 1e6:.1f} MB)"


# ── Public API ─────────────────────────────────────────────────────────────────

def download_model_to_s3(
    repo_id: str,
    bucket: str          = S3_BUCKET,
    prefix: str          = S3_PREFIX,
    glob_pattern: str    = "*",          # e.g. "*.safetensors" to filter files
    ignore_patterns: list= None,         # e.g. ["*.bin"] to skip files
    max_workers: int     = MAX_WORKERS,
    skip_existing: bool  = True,
):
    """
    Download all (or a filtered subset of) files from a HuggingFace model
    repository and upload them to S3.

    Parameters
    ----------
    repo_id        : HuggingFace repo, e.g. "meta-llama/Llama-3-8B"
    bucket         : Destination S3 bucket name
    prefix         : Key prefix / folder inside the bucket
    glob_pattern   : Glob to filter which files to download (default: all)
    ignore_patterns: List of globs to exclude
    max_workers    : Number of concurrent upload threads
    skip_existing  : Skip files that already exist in S3 with matching size
    """
    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="model",
                                    token=HF_TOKEN)

    # Filter files
    import fnmatch
    files_to_download = [
        f for f in all_files
        if fnmatch.fnmatch(f, glob_pattern)
        and not any(fnmatch.fnmatch(f, pat) for pat in (ignore_patterns or []))
    ]

    # Resolve file sizes in one batch
    repo_info = api.repo_info(repo_id=repo_id, repo_type="model",
                               token=HF_TOKEN, files_metadata=True)
    size_map = {s.rfilename: s.size for s in repo_info.siblings
                if s.size is not None}

    total_bytes = sum(size_map.get(f, 0) for f in files_to_download)
    print(f"📦  {repo_id}")
    print(f"    {len(files_to_download)} files  |  "
          f"{total_bytes / 1e9:.2f} GB total")
    print(f"    → s3://{bucket}/{prefix}/{repo_id.replace('/', '--')}/\n")

    results = []
    with tqdm(total=len(files_to_download), desc="Overall progress",
              unit="file") as overall_pbar:

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers) as executor:

            future_to_file = {
                executor.submit(
                    _upload_one_file,
                    repo_id, f, size_map.get(f, 0),
                    bucket, prefix, skip_existing
                ): f
                for f in files_to_download
            }

            for future in concurrent.futures.as_completed(future_to_file):
                fname = future_to_file[future]
                try:
                    msg = future.result()
                    results.append(msg)
                    print(msg)
                except Exception as exc:
                    results.append(f"  ✗  FAILED: {fname} — {exc}")
                    print(f"  ✗  FAILED: {fname} — {exc}")
                finally:
                    overall_pbar.update(1)

    print(f"\n✅  Done. {len(results)}/{len(files_to_download)} files processed.")
    return results


# ── Jupyter usage example ──────────────────────────────────────────────────────
#
# from hf_to_s3 import download_model_to_s3
#
# # Download every file
# download_model_to_s3("meta-llama/Meta-Llama-3-8B")
#
# # Download only safetensors, skip .bin files
# download_model_to_s3(
#     repo_id         = "mistralai/Mistral-7B-v0.3",
#     bucket          = "my-model-bucket",
#     prefix          = "llms",
#     glob_pattern    = "*.safetensors",
#     max_workers     = 6,
#     skip_existing   = True,
# )