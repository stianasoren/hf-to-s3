"""
HuggingFace → S3 Downloader  (Xet-accelerated)
================================================
Uses hf-xet (via huggingface_hub >= 0.32.0) for downloads, then streams
the reconstructed file directly into S3 via multipart upload.

Why Xet is faster than raw HTTP streaming:
  - Chunk-level deduplication: shared chunks across model shards are fetched once
  - Adaptive concurrency: hf-xet auto-tunes parallel CAS streams per network
  - Content-addressed reconstruction: integrity is verified at the chunk level
  - Local chunk cache: re-runs skip chunks that are already cached on disk

Xet activates automatically for Xet-enabled repos when hf-xet is installed.
For legacy LFS repos it falls back to normal HTTP — no code change needed.

Requirements:
    pip install "huggingface_hub>=0.32.0" hf-xet boto3 tqdm
"""

import boto3
import os
import io
import math
import concurrent.futures
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download, HfApi
from tqdm.notebook import tqdm  # Jupyter-friendly


# ── Configuration ─────────────────────────────────────────────────────────────

S3_BUCKET        = "your-s3-bucket-name"
S3_PREFIX        = "models"
HF_TOKEN         = os.getenv("HF_TOKEN")
AWS_REGION       = "us-east-1"

# Xet env-var tuning (optional — set before importing hf_xet / huggingface_hub)
# os.environ["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] = "16"  # pin concurrency
# os.environ["HF_XET_LOG_FILE"] = "/tmp/xet.log"          # debug logging

# S3 multipart tuning
CHUNK_SIZE       = 64 * 1024 * 1024   # 64 MB parts
MULTIPART_THRESH = 100 * 1024 * 1024  # use multipart above this size
MAX_WORKERS      = 4                   # parallel file uploads to S3


# ── S3 client ─────────────────────────────────────────────────────────────────

s3_client = boto3.client("s3", region_name=AWS_REGION)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _s3_key(repo_id: str, filename: str, prefix: str = S3_PREFIX) -> str:
    repo_slug = repo_id.replace("/", "--")
    return f"{prefix}/{repo_slug}/{filename}"


def _file_already_in_s3(bucket: str, key: str, expected_size: int) -> bool:
    try:
        head = s3_client.head_object(Bucket=bucket, Key=key)
        return head["ContentLength"] == expected_size
    except s3_client.exceptions.ClientError:
        return False


def _upload_file_to_s3(local_path: Path, bucket: str, key: str):
    """
    Stream a local file (written by hf-xet) into S3.
    Uses multipart upload for files above MULTIPART_THRESH.
    """
    file_size = local_path.stat().st_size

    if file_size <= MULTIPART_THRESH:
        with open(local_path, "rb") as f:
            s3_client.put_object(Bucket=bucket, Key=key, Body=f)
        return

    # ── Multipart upload ──────────────────────────────────────────────────────
    mpu = s3_client.create_multipart_upload(Bucket=bucket, Key=key)
    upload_id = mpu["UploadId"]
    parts = []

    try:
        num_parts = math.ceil(file_size / CHUNK_SIZE)
        with open(local_path, "rb") as f:
            with tqdm(total=file_size, unit="B", unit_scale=True,
                      desc=f"  ↑ S3 {local_path.name}", leave=False) as pbar:
                for part_number in range(1, num_parts + 1):
                    chunk = f.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    resp = s3_client.upload_part(
                        Bucket=bucket, Key=key,
                        UploadId=upload_id,
                        PartNumber=part_number,
                        Body=chunk,
                    )
                    parts.append({"PartNumber": part_number, "ETag": resp["ETag"]})
                    pbar.update(len(chunk))

        s3_client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id,
            MultipartUpload={"Parts": parts},
        )
    except Exception as exc:
        s3_client.abort_multipart_upload(Bucket=bucket, Key=key,
                                         UploadId=upload_id)
        raise exc


def _process_one_file(
    repo_id: str,
    filename: str,
    file_size: int,
    bucket: str,
    prefix: str,
    skip_existing: bool,
    local_cache_dir: Optional[str],
) -> str:
    """
    1. hf_hub_download  → triggers hf-xet for Xet repos (chunk dedup + adaptive concurrency)
    2. Stream the reconstructed local file → S3 multipart upload
    """
    key = _s3_key(repo_id, filename, prefix)

    if skip_existing and _file_already_in_s3(bucket, key, file_size):
        return f"  ⏭  skipped (exists in S3): {filename}"

    # hf_hub_download uses the Xet backend automatically when hf-xet is installed
    # and the repo is Xet-enabled; falls back to HTTP for LFS repos transparently.
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        token=HF_TOKEN,
        cache_dir=local_cache_dir,   # None = default HF cache (~/.cache/huggingface)
    )

    _upload_file_to_s3(Path(local_path), bucket, key)
    return f"  ✓  uploaded: {filename}  ({file_size / 1e6:.1f} MB)"


# ── Public API ─────────────────────────────────────────────────────────────────

def download_model_to_s3(
    repo_id: str,
    bucket: str           = S3_BUCKET,
    prefix: str           = S3_PREFIX,
    glob_pattern: str     = "*",
    ignore_patterns: list = None,
    max_workers: int      = MAX_WORKERS,
    skip_existing: bool   = True,
    local_cache_dir: str  = None,   # set to a fast local path, e.g. /tmp/hf_cache
):
    """
    Download a HuggingFace model to S3, using hf-xet for accelerated transfers.

    Parameters
    ----------
    repo_id          : HuggingFace repo, e.g. "meta-llama/Meta-Llama-3-8B"
    bucket           : Destination S3 bucket
    prefix           : Key prefix inside the bucket
    glob_pattern     : Glob to select files (default: all). e.g. "*.safetensors"
    ignore_patterns  : Globs to exclude, e.g. ["*.bin", "*.pt"]
    max_workers      : Concurrent S3 upload threads
    skip_existing    : Skip files already in S3 with matching size
    local_cache_dir  : Override HF cache dir (useful for fast ephemeral storage)

    Notes
    -----
    - hf-xet activates automatically for Xet-enabled repos (huggingface_hub >= 0.32.0)
    - Legacy LFS repos fall back to normal HTTP download — no code change needed
    - Files are cached locally by hf_hub_download before upload; ensure enough
      disk space for the largest single file in the repo
    - To tune Xet concurrency: set HF_XET_FIXED_DOWNLOAD_CONCURRENCY env var
    """
    import fnmatch

    api = HfApi()
    all_files = list(api.list_repo_files(repo_id=repo_id, repo_type="model",
                                          token=HF_TOKEN))

    files_to_process = [
        f for f in all_files
        if fnmatch.fnmatch(f, glob_pattern)
        and not any(fnmatch.fnmatch(f, p) for p in (ignore_patterns or []))
    ]

    # Resolve file sizes
    repo_info = api.repo_info(repo_id=repo_id, repo_type="model",
                               token=HF_TOKEN, files_metadata=True)
    size_map = {s.rfilename: (s.size or 0) for s in repo_info.siblings}

    total_bytes = sum(size_map.get(f, 0) for f in files_to_process)
    print(f"📦  {repo_id}")
    print(f"    {len(files_to_process)} files  |  {total_bytes / 1e9:.2f} GB")
    print(f"    → s3://{bucket}/{prefix}/{repo_id.replace('/', '--')}/")
    print(f"    xet: {'enabled ✓' if _hf_xet_available() else 'not installed — using HTTP fallback'}\n")

    results = []
    with tqdm(total=len(files_to_process), desc="Overall", unit="file") as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    _process_one_file,
                    repo_id, f, size_map.get(f, 0),
                    bucket, prefix, skip_existing, local_cache_dir
                ): f
                for f in files_to_process
            }
            for future in concurrent.futures.as_completed(futures):
                fname = futures[future]
                try:
                    msg = future.result()
                except Exception as exc:
                    msg = f"  ✗  FAILED: {fname} — {exc}"
                results.append(msg)
                print(msg)
                pbar.update(1)

    print(f"\n✅  Done. {len(results)}/{len(files_to_process)} files processed.")
    return results


def _hf_xet_available() -> bool:
    try:
        import hf_xet  # noqa: F401
        return True
    except ImportError:
        return False


# ── Jupyter usage ──────────────────────────────────────────────────────────────
#
# import os
# os.environ["HF_TOKEN"] = "hf_..."
#
# from hf_to_s3_xet import download_model_to_s3
#
# # Basic — downloads all files, Xet kicks in automatically for supported repos
# download_model_to_s3("mistralai/Mistral-7B-v0.3")
#
# # Selective — only safetensors, custom cache dir on fast ephemeral storage
# download_model_to_s3(
#     repo_id         = "meta-llama/Meta-Llama-3-8B",
#     bucket          = "my-model-bucket",
#     prefix          = "llms",
#     glob_pattern    = "*.safetensors",
#     ignore_patterns = ["*.bin"],
#     max_workers     = 6,
#     local_cache_dir = "/tmp/hf_cache",   # fast NVMe if available
# )
#
# # Pin Xet download concurrency for high-bandwidth environments
# os.environ["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] = "32"
# download_model_to_s3("google/gemma-7b")