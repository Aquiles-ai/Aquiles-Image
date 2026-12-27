import asyncio
import base64
import io

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image as PILImage
from pydantic import ValidationError

from aquilesimage.models import EditImageBodyJsonParam, ImageRefParam
from aquilesimage.utils.errors import (
    format_validation_errors,
    openai_error_response,
)
from aquilesimage.utils.image_inputs import (
    decode_base64,
    decode_data_url,
    read_image_ref,
)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _detail(exc: HTTPException) -> dict:
    return exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}


def test_openai_error_response_shape():
    response = openai_error_response(400, "Bad prompt", param="prompt", code="invalid_value")

    assert response.status_code == 400
    payload = response.body.decode()
    assert '"error"' in payload
    import json

    body = json.loads(payload)
    assert body == {
        "error": {
            "message": "Bad prompt",
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "invalid_value",
        }
    }


def test_openai_error_response_defaults_by_status():
    import json

    rate_limited = json.loads(openai_error_response(429, "Slow down").body.decode())
    assert rate_limited["error"]["type"] == "rate_limit_error"
    assert rate_limited["error"]["code"] == "rate_limit_exceeded"

    server_error = json.loads(openai_error_response(503, "Unavailable").body.decode())
    assert server_error["error"]["type"] == "server_error"
    assert server_error["error"]["code"] == "service_unavailable"


def test_format_validation_errors():
    message, param = format_validation_errors(
        [
            {
                "loc": ("body", "quality"),
                "msg": "Input should be 'low', 'medium' or 'high'",
                "type": "literal_error",
            },
            {"loc": ("body", "images"), "msg": "Field required", "type": "missing"},
        ]
    )

    assert param == "quality"
    assert "Invalid value for 'quality'" in message
    assert "Missing required parameter: 'images'" in message


def test_edit_json_body_accepts_url_and_data_url_refs():
    body = EditImageBodyJsonParam.model_validate(
        {
            "model": "black-forest-labs/FLUX.2-klein-4B",
            "prompt": "remove the background",
            "images": [{"image_url": "https://example.com/a.png"}, {"image_url": "data:image/png;base64,AAAA"}],
            "quality": "high",
        }
    )

    assert len(body.images) == 2
    assert body.response_format == "url"
    assert body.output_format == "png"
    assert body.size == "auto"


def test_edit_json_body_rejects_too_many_images_and_long_prompt():
    refs = [{"image_url": "https://example.com/a.png"}] * 17
    with pytest.raises(ValidationError):
        EditImageBodyJsonParam.model_validate({"prompt": "edit", "images": refs})

    with pytest.raises(ValidationError):
        EditImageBodyJsonParam.model_validate({"prompt": "x" * 32001, "images": refs[:1]})


def test_decode_data_url_and_raw_base64():
    raw = _png_bytes()

    assert decode_data_url("data:image/png;base64," + base64.b64encode(raw).decode()) == raw
    assert decode_base64(base64.b64encode(raw).decode()) == raw


def test_decode_data_url_rejects_non_base64():
    with pytest.raises(HTTPException) as exc_info:
        decode_data_url("data:image/png,notbase64")

    assert exc_info.value.status_code == 400
    assert _detail(exc_info.value)["code"] == "invalid_image"


def test_read_image_ref_data_url_and_raw_base64():
    raw = _png_bytes()

    data_url = "data:image/png;base64," + base64.b64encode(raw).decode()
    assert asyncio.run(read_image_ref(ImageRefParam(image_url=data_url), "images[0]")) == raw

    raw_b64 = base64.b64encode(raw).decode()
    assert asyncio.run(read_image_ref(ImageRefParam(image_url=raw_b64), "images[0]")) == raw


def test_read_image_ref_downloads_http_url():
    raw = _png_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://example.com/a.png")
        return httpx.Response(200, content=raw)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await read_image_ref(
                ImageRefParam(image_url="https://example.com/a.png"),
                "images[0]",
                client=client,
            )

    assert asyncio.run(run()) == raw


def test_read_image_ref_http_error():
    transport = httpx.MockTransport(lambda request: httpx.Response(404))

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await read_image_ref(
                ImageRefParam(image_url="https://example.com/missing.png"),
                "images[2]",
                client=client,
            )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(run())

    detail = _detail(exc_info.value)
    assert exc_info.value.status_code == 400
    assert detail["param"] == "images[2].image_url"
    assert detail["code"] == "invalid_image"


def test_read_image_ref_rejects_file_id_and_bad_refs():
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(read_image_ref(ImageRefParam(file_id="file-123"), "images[0]"))
    assert _detail(exc_info.value)["param"] == "images[0].file_id"
    assert _detail(exc_info.value)["code"] == "unsupported_parameter"

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(read_image_ref(ImageRefParam(), "images[0]"))
    assert _detail(exc_info.value)["code"] == "missing_required_parameter"

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            read_image_ref(
                ImageRefParam(image_url="https://example.com/a.png", file_id="file-1"),
                "images[0]",
            )
        )
    assert _detail(exc_info.value)["code"] == "invalid_value"

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(read_image_ref(ImageRefParam(image_url="ftp://example.com/a.png"), "images[0]"))
    assert _detail(exc_info.value)["code"] == "invalid_image"
