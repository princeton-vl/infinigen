import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "integration_v2"
sys.path.insert(0, str(_SCRIPTS))

import usd_roundtrip  # noqa: E402


@pytest.mark.parametrize("offset,passed", [(0.01, True), (0.2, False)])
def test_score_passes_only_a_render_close_to_its_reference(offset, passed):
    reference = np.full((4, 4, 3), 0.5)

    assert usd_roundtrip.score(reference + offset, reference)["passed"] is passed


def test_score_fails_a_round_trip_without_a_render():
    scored = usd_roundtrip.score(None, np.zeros((4, 4, 3)))

    assert not scored["passed"]
    assert scored["psnr"] is None
