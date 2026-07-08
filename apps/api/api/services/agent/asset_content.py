"""Helpers for text and native multimodal asset content."""

import base64
import binascii
import re
from typing import Any

from api.db.models import AssetRecord
from api.services.agent.runtime import BinaryImage

_DATA_URI_RE = re.compile(r"^data:(?P<media_type>[^;]+);base64,(?P<data>.+)$", re.DOTALL)


def asset_image_parts(asset: AssetRecord) -> list[dict[str, Any]]:
    return [part for part in asset.content_parts if _is_image_part(part)]


def asset_has_images(asset: AssetRecord) -> bool:
    return bool(asset_image_parts(asset))


def make_binary_image(part: dict[str, Any], *, identifier: str | None = None) -> BinaryImage:
    media_type, data = decode_image_part(part)
    return BinaryImage(data=data, media_type=media_type, identifier=identifier)


def image_url_block(part: dict[str, Any]) -> dict[str, Any]:
    """Render an image asset part as an OpenAI `image_url` content block (data URI)."""
    media_type, data = decode_image_part(part)
    b64 = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


def decode_image_part(part: dict[str, Any]) -> tuple[str, bytes]:
    raw_data = (
        part.get("data_base64") or part.get("base64") or part.get("b64") or part.get("data") or ""
    )
    if not isinstance(raw_data, str) or not raw_data:
        raise ValueError("Image asset part is missing base64 data.")

    data_uri_match = _DATA_URI_RE.match(raw_data)
    if data_uri_match:
        media_type = data_uri_match.group("media_type")
        raw_data = data_uri_match.group("data")
    else:
        media_type = (
            part.get("media_type")
            or part.get("mime_type")
            or part.get("content_type")
            or "image/png"
        )

    try:
        return str(media_type), base64.b64decode(raw_data, validate=True)
    except binascii.Error as exc:
        raise ValueError("Image asset part contains invalid base64 data.") from exc


def image_part_public_metadata(part: dict[str, Any]) -> dict[str, Any]:
    media_type = part.get("media_type") or part.get("mime_type") or part.get("content_type")
    if isinstance(part.get("data"), str):
        data_uri_match = _DATA_URI_RE.match(part["data"])
        if data_uri_match:
            media_type = data_uri_match.group("media_type")
    return {
        "type": "image",
        "media_type": media_type or "image/png",
        "name": part.get("name") or part.get("filename") or "",
        "detail": part.get("detail") or "",
    }


def content_parts_without_binary(parts: list[Any]) -> list[Any]:
    safe_parts: list[Any] = []
    for part in parts:
        if not isinstance(part, dict):
            safe_parts.append(part)
            continue
        if _is_image_part(part):
            safe_parts.append(image_part_public_metadata(part))
            continue
        safe_parts.append(part)
    return safe_parts


def _is_image_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    part_type = str(part.get("type") or part.get("kind") or "").lower()
    media_type = str(
        part.get("media_type") or part.get("mime_type") or part.get("content_type") or ""
    ).lower()
    raw_data = part.get("data")
    if isinstance(raw_data, str) and raw_data.startswith("data:image/"):
        return True
    return "image" in part_type or media_type.startswith("image/")
