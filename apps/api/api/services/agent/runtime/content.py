"""Content types for multimodal agent prompts.

UserContent is the union type that appears throughout context_builder.py and
compaction.py as the element type of list[UserContent] prompts. TextContent blocks
and BinaryImage blocks are interleaved so images appear at the correct position in
the model's attention window, not floated to the end.

message_format.py converts these to OpenAI chat-completions content blocks
(type=text / type=image_url with a data-URI).
"""

from dataclasses import dataclass


@dataclass
class TextContent:
    content: str


@dataclass
class BinaryImage:
    data: bytes
    media_type: str
    identifier: str | None = None


UserContent = TextContent | BinaryImage
