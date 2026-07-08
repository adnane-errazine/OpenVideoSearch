"""Format UserContent parts into OpenAI chat-completions content blocks.

OpenAI's chat completions API accepts message content as either a plain string or an
array of content blocks. We always use the array form when the prompt contains images.

TextContent  → {"type": "text", "text": "..."}
BinaryImage  → {"type": "image_url", "image_url": {"url": "data:<media_type>;base64,<b64>"}}

The data-URI form works for both OpenAI (gpt-4o) and local vLLM endpoints that support
the OpenAI vision format. BinaryImage.identifier is deliberately not included in the
content block — it's a local tracking field used by asset_content.py, not part of the
API spec.
"""

import base64

from .content import BinaryImage, TextContent, UserContent


def format_user_content(parts: list[UserContent]) -> list[dict]:
    result = []
    for part in parts:
        if isinstance(part, TextContent):
            result.append({"type": "text", "text": part.content})
        elif isinstance(part, BinaryImage):
            b64 = base64.b64encode(part.data).decode()
            url = f"data:{part.media_type};base64,{b64}"
            result.append({"type": "image_url", "image_url": {"url": url}})
    return result
