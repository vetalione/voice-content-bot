# Voice Content Bot

Turns the owner's Telegram voice messages into navigation for subscribers and
private content drafts.

- **In the channel:** the bot replies to every new voice/audio post with a short
  teaser and clickable timecodes for the whole recording.
- **In the owner's private chat:** a report with ready Threads posts and Reels
  scripts, plus what the recording cost.

Forwarding a recording to the bot in private runs the same pipeline without
posting anything to the channel. Use it for testing and for old recordings.

## How it works

```
Telegram webhook → job queue → Groq Whisper → Claude → channel reply + owner report
```

1. **Transcription.** Whisper (`whisper-large-v3` on Groq) returns text with
   segment timestamps. Files up to 25 minutes go in one request; longer ones are
   split into 10-minute chunks with a small overlap (without re-encoding), because
   Groq limits audio seconds per hour. When the main model's limit is exhausted for more than 30
   seconds, the chunk goes to `whisper-large-v3-turbo`, which has its own limit.
2. **Reading the recording.** One Claude request sees the full transcript with
   numbered lines and returns chapters, ideas and the teaser
   (`prompts/recording_analysis.md`). Claude names line numbers, the application
   turns them into times, so a timecode always points at a real moment.
3. **Teaser.** Published right away as a reply to the recording. Telegram makes
   `MM:SS` clickable only in a reply to that recording, so the teaser and all
   timecodes are one message. If the reply is impossible, the owner gets an error;
   the bot never posts a standalone message.
4. **Drafts.** Threads posts and Reels scripts are written in parallel, one Claude
   request per idea. A failed draft becomes a warning in the report.

Every finished step is stored as a checkpoint, so re-running the same recording
after a restart does not pay for it twice.

## Models and cost

All text work uses the Anthropic API through the official `anthropic` SDK. The
owner switches the model with `/settings` in the private chat; the choice applies
to new recordings and survives redeploys when checkpoints live in Supabase.

| Model | Input / 1M tokens | Output / 1M tokens |
|---|---:|---:|
| Opus 5.6 (default) | $4 | $20 |
| Sonnet 5.6 | $2 | $10 |
| Haiku 5.5 | $0.10 | $0.50 |

The report shows tokens and an estimate by these list prices for each recording.
The invoice in Claude Console is authoritative; a monthly spend limit can be set
there too. API usage is billed separately from a Claude subscription.

Claude does not accept audio, which is why Whisper stays. Groq's paid price for
`whisper-large-v3` is $0.111 per hour of audio; its free tier may be enough.

## Configuration

[.env.example](.env.example) lists every setting that matters. Required:

| Variable | What it is |
|---|---|
| `BOT_TOKEN` | Telegram bot token |
| `ALLOWED_CHANNEL_ID` | the one channel the bot works in |
| `OWNER_TELEGRAM_ID` | who receives reports and may use `/settings` |
| `ANTHROPIC_API_KEY` | Claude Console key (`sk-ant-api...`), not a subscription token |
| `GROQ_API_KEY` | Whisper transcription |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | only with `CHECKPOINT_BACKEND=supabase` |

Variables of earlier versions (`OPENROUTER_*`, `TEXT_PROVIDER`, `SEMANTIC_*`,
`CLAUDE_*`, `GROQ_LLM_*` and similar) are ignored and can be deleted.

`GET /health` shows whether the service is configured (`missing_env`), the default
model and the queue.

To make drafts sound like the author, fill in `prompts/VOICE_STYLE.md`: a few real
posts pasted there change the output more than any setting.

## Checkpoints

`CHECKPOINT_BACKEND=supabase` keeps results across Render deploys: run
[migrations/001_checkpoints.sql](migrations/001_checkpoints.sql) once in the
Supabase SQL editor. `sqlite` is for local use, since Render Free storage is wiped
on every restart. `none` disables checkpoints and the `/settings` choice.

The table stores transcripts, answers, drafts and publication markers, never
credentials or audio. The job queue itself lives in memory: a job lost to a restart
is not resumed automatically. Forward the recording to the bot to run it again.

## Deploying on Render

`render.yaml` is a Blueprint for a free Docker web service. `autoDeploy` is on, so
a merge to `main` goes live by itself. Use one instance and `JOB_CONCURRENCY=1`.

A free service sleeps after 15 minutes without incoming requests. A recording is
normally processed well within that window. To keep the service awake anyway, run
[scripts/render_health_cron.sql](scripts/render_health_cron.sql) in Supabase or
`python scripts/watch_health.py --url https://YOUR-SERVICE.onrender.com/health` on
a computer that stays on.

Webhook setup, needed once per bot or URL change: `python scripts/set_webhook.py set`
(`info` shows the current state).

## Development

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
.venv/bin/ruff check app tests scripts
```

Tests never touch the network: Telegram, Groq and Anthropic are replaced by fakes.
