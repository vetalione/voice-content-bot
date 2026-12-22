"""What one recording turns into: an analysis, a teaser and private drafts."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.models.media import RecordingMetadata
from app.services.usage import RecordingUsage
from app.utils.timecode import format_timecode


class Idea(BaseModel):
    """One self-contained thought worth a draft, located in the recording."""

    id: str
    title: str
    claim: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    #: The author's own words from the transcript; drafts are grounded in them.
    excerpt: str = ""
    for_threads: bool = False
    for_reels: bool = False


class TeaserTimestamp(BaseModel):
    """One line of the table of contents under the voice message."""

    seconds: float = Field(ge=0.0)
    label: str = Field(min_length=1, max_length=120)

    @property
    def timecode(self) -> str:
        return format_timecode(self.seconds)


class ChannelTeaser(BaseModel):
    """The editorial teaser published under the original channel post."""

    teaser: str = Field(min_length=1)
    timestamps: list[TeaserTimestamp] = Field(default_factory=list)

    @field_validator("teaser")
    @classmethod
    def _clean(cls, value: str) -> str:
        return value.strip()

    def render(self, include_timestamps: bool = True) -> str:
        """Plain-text channel message body.

        Telegram makes ``MM:SS`` clickable by itself, but only inside a message
        that replies to the recording, so everything goes into that one message.
        """
        body = self.teaser
        if include_timestamps and self.timestamps:
            lines = "\n".join(f"{item.timecode} — {item.label}" for item in self.timestamps)
            body = f"{body}\n\n{lines}"
        return body


class RecordingBrief(BaseModel):
    """Everything Claude found in one pass over the full transcript."""

    teaser: ChannelTeaser
    ideas: list[Idea] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    """A ready Threads post or Reels script, tied to its place in the recording."""

    title: str
    text: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)

    @property
    def timecode(self) -> str:
        return f"{format_timecode(self.start_seconds)}–{format_timecode(self.end_seconds)}"


class DraftBatch(BaseModel):
    drafts: list[Draft] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Everything one processed recording produced."""

    metadata: RecordingMetadata
    teaser: ChannelTeaser
    ideas: list[Idea] = Field(default_factory=list)
    threads: list[Draft] = Field(default_factory=list)
    reels: list[Draft] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    transcript_text: str = Field(default="", repr=False)
    usage: RecordingUsage = Field(default_factory=RecordingUsage)
