"""Guard the inference settings the application depends on.

The confidence threshold is *not* a measured operating point: 0.25 is
ultralytics' library default. It must be re-measured on a new validation split
before any metrics are reported, so this test only protects the contract
(a usable default, configurable, bounded) rather than pinning a tuned value.
"""

from __future__ import annotations

from app.core.config import Settings


def test_default_confidence_threshold_is_the_library_default() -> None:
    # Read the declared default rather than a constructed instance, so an
    # environment variable on the machine running the tests cannot mask a
    # regression.
    assert Settings.model_fields["confidence_threshold"].default == 0.25


def test_confidence_threshold_is_still_configurable() -> None:
    assert Settings(confidence_threshold=0.4).confidence_threshold == 0.4


def test_confidence_threshold_stays_within_bounds() -> None:
    assert Settings(confidence_threshold=0.0).confidence_threshold == 0.0
    assert Settings(confidence_threshold=1.0).confidence_threshold == 1.0
