"""
Optional enhancement: if ANTHROPIC_API_KEY is set, ask Claude's vision model
for a short qualitative critique to sit alongside the heuristic scorecard.

This is entirely optional. The app works fully without it — see analysis.py
for the no-key heuristic engine that IS the demo path. This module exists so
the productionized version of this tool (image in -> rubric prompt -> richer
judgment call) has a real, working seam rather than a TODO comment.
"""

from __future__ import annotations

import base64
import os

RUBRIC_PROMPT = """You are auditing an image against a checklist of visual
signatures common in generic AI-generated or AI-assisted output:
1. Default purple/blue Tailwind-style accent colors
2. Uncanny left-right symmetry (faces or layouts)
3. Uniform equal-weight grid with no visual hierarchy
4. Dead-center composition (centered subject/hero, nothing off-balance)
5. Flat, shadowless, stock-photo-style lighting

In 3-4 sentences, name which of these (if any) you see and give one concrete,
actionable fix. Be specific about what's in THIS image, not generic advice."""


def is_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def get_llm_critique(image_bytes: bytes, media_type: str = "image/png") -> str | None:
    """Return a short qualitative critique string, or None if no API key
    is configured / the call fails. Never raises — this is a best-effort
    enhancement layered on top of the always-available heuristic scorecard.
    """
    if not is_available():
        return None

    try:
        import anthropic

        client = anthropic.Anthropic()
        b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": RUBRIC_PROMPT},
                    ],
                }
            ],
        )
        return response.content[0].text
    except Exception as exc:  # noqa: BLE001 - best-effort enhancement only
        return f"(LLM critique unavailable: {exc})"
