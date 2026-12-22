"""Renders the private owner report as Telegram HTML.

Deliberately never includes the raw transcript: it is long, it is the least
useful part of the report, and it is not what the owner needs to act. The
transcript goes out as a separate .txt document only when
``ENABLE_FULL_TRANSCRIPT=true``.
"""

from __future__ import annotations

from app.models.content import Draft, PipelineResult
from app.models.media import RecordingMetadata, SourceMode
from app.services.claude_models import title_of
from app.services.usage import RecordingUsage
from app.telegram.formatting import escape
from app.utils.timecode import format_timecode

_MODE_LABELS = {
    SourceMode.CHANNEL: "канал (продакшн)",
    SourceMode.PRIVATE: "приватный тест/архив",
}


def render_metadata(meta: RecordingMetadata) -> str:
    lines = [
        "<b>🎙 Запись обработана</b>",
        f"Режим: {escape(_MODE_LABELS.get(meta.mode, meta.mode.value))}",
        f"Тип: {escape(meta.kind)}" + (" (форвард)" if meta.forwarded else ""),
        f"Длительность: {format_timecode(meta.duration_seconds)}",
        f"Источник: <code>{meta.source_chat_id}</code> / msg <code>{meta.source_message_id}</code>",
    ]
    if meta.chat_title:
        lines.insert(2, f"Канал: {escape(meta.chat_title)}")
    if meta.posted_at:
        lines.append(f"Опубликовано: {meta.posted_at:%Y-%m-%d %H:%M} UTC")
    lines.append(
        f"Транскрипт: {meta.transcript_words} слов / {meta.transcript_chars} симв."
        f" · чанков: {meta.chunks}"
    )
    if meta.detected_language:
        lines.append(f"Язык: {escape(meta.detected_language)}")
    if meta.mode is SourceMode.CHANNEL:
        if meta.published:
            lines.append(f"Тизер опубликован ✅ (msg {meta.published_message_id})")
        else:
            lines.append("Тизер <b>не</b> опубликован ⚠️")
    else:
        lines.append("В канал ничего не отправлялось (приватный режим)")
    lines.append(f"Время обработки: {meta.processing_seconds:.0f} c")
    return "\n".join(lines)


def render_usage(usage: RecordingUsage) -> str:
    if not usage.requests:
        return "Claude: всё взято из сохранённых результатов, новых запросов не было"
    models = ", ".join(title_of(model) for model in usage.models)
    return (
        f"Claude ({escape(models)}): запросов {usage.requests}, "
        f"токенов {usage.input_tokens} на входе и {usage.output_tokens} на выходе, "
        f"примерно ${usage.cost_usd:.2f}"
    )


def render_teaser_preview(result: PipelineResult) -> str:
    body = result.teaser.render(include_timestamps=True)
    header = (
        "<b>📣 Тизер для канала</b>"
        if result.metadata.mode is SourceMode.CHANNEL
        else "<b>📣 Тизер (только для проверки, не опубликован)</b>"
    )
    return f"{header}\n<blockquote>{escape(body)}</blockquote>"


def render_threads(drafts: list[Draft]) -> str:
    if not drafts:
        return "<b>🧵 Threads</b>\nНичего не дотянуло до поста в этой записи."
    blocks = [f"<b>🧵 Threads — {len(drafts)} кандидат(ов)</b>"]
    for index, item in enumerate(drafts, start=1):
        blocks.append(
            f"<b>{index}. {escape(item.title)}</b>\n⏱ {item.timecode}\n\n{escape(item.text)}"
        )
    return "\n\n".join(blocks)


def render_reels(drafts: list[Draft]) -> str:
    if not drafts:
        return "<b>🎬 Reels</b>\nНи один фрагмент не годится для Reels."
    blocks = [f"<b>🎬 Reels — {len(drafts)} кандидат(ов)</b>"]
    for index, item in enumerate(drafts, start=1):
        # Russian speech runs at about 2.4 words per second.
        seconds = max(10, round(len(item.text.split()) / 2.4))
        blocks.append(
            f"<b>{index}. {escape(item.title)}</b>\n"
            f"⏱ {item.timecode}  ·  ~{seconds} сек\n"
            f"<b>СЦЕНАРИЙ</b>\n{escape(item.text)}"
        )
    return "\n\n".join(blocks)


def render_report(result: PipelineResult) -> str:
    """Full owner report, ready for :func:`split_html_message`."""
    sections = [
        f"{render_metadata(result.metadata)}\n{render_usage(result.usage)}",
        render_teaser_preview(result),
        render_threads(result.threads),
        render_reels(result.reels),
    ]
    if result.warnings:
        warnings = "\n".join(f"• {escape(item)}" for item in result.warnings)
        sections.append(f"<b>⚠️ Предупреждения</b>\n{warnings}")

    return "\n\n".join(sections)


def render_failure(mode: SourceMode, chat_id: int, message_id: int, error: BaseException) -> str:
    """Owner notification for a job that ultimately failed."""
    return "\n".join(
        [
            "<b>❌ Обработка записи не удалась</b>",
            f"Режим: {escape(_MODE_LABELS.get(mode, mode.value))}",
            f"Источник: <code>{chat_id}</code> / msg <code>{message_id}</code>",
            f"Ошибка: <code>{escape(type(error).__name__)}</code>",
            f"<blockquote>{escape(str(error)[:1500])}</blockquote>",
            "",
            "Проверь, появился ли тизер под голосовым. Чтобы повторить, перешли "
            "голосовое боту в личку: тизер, тайм-коды и черновики придут сюда.",
        ]
    )
