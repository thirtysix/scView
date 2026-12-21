"""LICENSE and NOTICE ship in every image: each build context (backend, frontend, converter)
holds a copy of the root files, because a build context cannot see the repo root. The copies
must stay byte-identical to the root files, and each Dockerfile must copy them in.

Skips where the repo root is not there (a test run inside an image, with only tests mounted).
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTEXTS = ("backend", "frontend", "converter")
FILES = ("LICENSE", "NOTICE")

pytestmark = pytest.mark.skipif(
    not (ROOT / "NOTICE").is_file(), reason="repo root (LICENSE, NOTICE) not available"
)


@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("name", FILES)
def test_copy_is_identical_to_the_root_file(context, name):
    copy = ROOT / context / name
    assert copy.is_file(), f"{context}/{name} is missing: cp {name} {context}/"
    assert copy.read_bytes() == (ROOT / name).read_bytes(), (
        f"{context}/{name} differs from the root {name}: cp {name} {context}/"
    )


@pytest.mark.parametrize("context", CONTEXTS)
def test_dockerfile_copies_them_into_the_image(context):
    dockerfile = (ROOT / context / "Dockerfile").read_text()
    assert "COPY LICENSE NOTICE /usr/share/doc/scview/" in dockerfile
