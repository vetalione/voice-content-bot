"""Rendering contracts of the public teaser."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.content import ChannelTeaser, Draft, TeaserTimestamp


def test_teaser_render_includes_timestamps_only_when_asked():
    teaser = ChannelTeaser(
        teaser="  Тизер.  ",
        timestamps=[
            TeaserTimestamp(seconds=0, label="Начало"),
            TeaserTimestamp(seconds=3725, label="Финал"),
        ],
    )
    assert teaser.render() == "Тизер.\n\n00:00 — Начало\n1:02:05 — Финал"
    assert teaser.render(include_timestamps=False) == "Тизер."


def test_teaser_text_is_required():
    with pytest.raises(ValidationError):
        ChannelTeaser(teaser="")


def test_draft_exposes_its_place_in_the_recording():
    draft = Draft(title="t", text="x", start_seconds=65, end_seconds=130)
    assert draft.timecode == "01:05–02:10"
