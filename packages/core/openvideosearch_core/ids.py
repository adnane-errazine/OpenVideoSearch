"""Short unique ID generation for all persistent records.

Uses nanoid with size=11 over the URL-safe alphabet (A-Za-z0-9_-, 64 chars),
giving 64^11 ≈ 7.4 × 10^19 combinations — negligible collision probability at
any realistic record volume.
"""

from nanoid import generate


def generate_id() -> str:
    return generate(size=11)
