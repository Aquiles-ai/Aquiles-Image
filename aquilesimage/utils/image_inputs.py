"""Load image references used by the OpenAI-compatible JSON image edit API."""

from __future__ import annotations

import base64
from typing import Optional

import httpx

from aquilesimage.models import ImageRefParam
from aquilesimage.utils.errors import api_error

MAX_EDIT_IMAGE_BYTES = 50 * 1024 * 1024
_DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


def decode_base64(data: str, param: str = "image_url") -> bytes:
    compact = "".join(data.split())
    if not compact:
        raise api_error(400, "Image data is empty.", param=param, code="invalid_image")
    try:
        return base64.b64decode(compact, validate=True)
    except Exception as exc:
        raise api_error(400, f"Invalid base64 image data: {exc}", param=param, code="invalid_image") from exc


def decode_data_url(data_url: str, param: str = "image_url") -> bytes:
    if "," not in data_url:
        raise api_error(400, "Invalid data URL: missing ',' separator.", param=param, code="invalid_image")
    header, encoded = data_url.split(",", 1)
    if ";base64" not in header.lower():
        raise api_error(400, "Only base64-encoded data URLs are supported.", param=param, code="invalid_image")
    return decode_base64(encoded, param)


async def fetch_image_url(
    url: str,
    param: str = "image_url",
    *,
    client: Optional[httpx.AsyncClient] = None,
) -> bytes:
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(follow_redirects=True, timeout=_DEFAULT_TIMEOUT)
    try:
        async with client.stream("GET", url) as response:
            if response.status_code >= 400:
                raise api_error(
                    400,
                    f"Failed to download image (HTTP {response.status_code}).",
                    param=param,
                    code="invalid_image",
                )
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > MAX_EDIT_IMAGE_BYTES:
                    raise api_error(
                        400,
                        "Image exceeds the 50 MB limit.",
                        param=param,
                        code="invalid_image",
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except httpx.HTTPError as exc:
        raise api_error(400, f"Failed to download image: {exc}", param=param, code="invalid_image") from exc
    finally:
        if owns_client:
            await client.aclose()


def validate_image_ref(ref: ImageRefParam, field: str) -> None:
    image_url = ref.image_url.strip() if isinstance(ref.image_url, str) else ""
    file_id = ref.file_id.strip() if isinstance(ref.file_id, str) else ""
    if image_url and file_id:
        raise api_error(
            400,
            "Provide exactly one of image_url or file_id.",
            param=field,
            code="invalid_value",
        )
    if file_id:
        raise api_error(
            400,
            "file_id is not supported; provide image_url with a public URL or base64 data URL.",
            param=f"{field}.file_id",
            code="unsupported_parameter",
        )
    if not image_url:
        raise api_error(
            400,
            "Provide image_url with a public URL or base64 data URL.",
            param=f"{field}.image_url",
            code="missing_required_parameter",
        )


async def read_image_ref(
    ref: ImageRefParam,
    field: str,
    *,
    client: Optional[httpx.AsyncClient] = None,
) -> bytes:
    validate_image_ref(ref, field)
    value = ref.image_url.strip()
    param = f"{field}.image_url"

    if value.startswith("data:"):
        raw = decode_data_url(value, param)
    elif value.startswith(("http://", "https://")):
        raw = await fetch_image_url(value, param, client=client)
    elif "://" in value:
        raise api_error(
            400,
            "image_url must be an http(s) URL, a base64 data URL, or raw base64 data.",
            param=param,
            code="invalid_image",
        )
    else:
        raw = decode_base64(value, param)

    if not raw:
        raise api_error(400, "Image data is empty.", param=param, code="invalid_image")
    if len(raw) > MAX_EDIT_IMAGE_BYTES:
        raise api_error(400, "Image exceeds the 50 MB limit.", param=param, code="invalid_image")
    return raw
