# moss-live

[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Full-duplex **MOSS-Live 1.1** voice inside [Hermes Agent](https://github.com/NousResearch/hermes-agent)'s
Desktop app, with real work delegated to Hermes while you keep talking.

Press the mic in the composer, speak, hear MOSS answer in Chinese. Ask it to look something up
that needs files, a terminal, the web, or messages, and the voice model hands the job to Hermes
over the api server, keeps the conversation going, and reads the outcome aloud when it lands.
Several jobs can be in flight at once; a job that stops because it needs *your* permission
answers with a short "please check the Desktop" line instead of hanging the lane.

Your `MOSS_API_KEY` stays server-side: the relay opens the upstream socket in the backend and
the key is spent only in the handshake header. It never reaches the renderer, a response body,
or a log line.

---

## Requires

- **Hermes Agent with the Desktop app** — the composer control is a Desktop plugin; the CLI,
  TUI and messaging gateways get delegated work but no microphone.
- **Hermes >= 0.23.0**, and a running gateway with the `api_server` platform (default port
  **8642**) if you want delegation. Without it the call still works as pure conversation; the
  panel simply reports that Hermes work is unavailable.
- **A MOSS-Live API key** from [platform.moss.cn](https://platform.moss.cn).
- **Nothing to install on the Python side** — `websockets`, `fastapi` and `httpx` already ship
  in the Hermes runtime, so this plugin deliberately declares no dependencies (see
  [Why there is no `pyproject.toml`](#why-there-is-no-pyprojecttoml)).

## Install

```bash
hermes plugins install linysky/hermes-moss-live
```

Because the manifest declares `requires_env: MOSS_API_KEY`, the installer prompts for the key
and writes it into the active home's `.env`. If you install by hand, put it there yourself:

```bash
# macOS/Linux ~/.hermes  ·  Windows %LOCALAPPDATA%\hermes
echo 'MOSS_API_KEY=your-key' >> ~/.hermes/.env
```

Then enable it in the home the Desktop is serving:

```bash
hermes plugins enable moss-live
```

**Restart Hermes Desktop.** Two independent reasons: plugin API routes are mounted once at
web-server import, and the Desktop half is a *copy* under `desktop-plugins/` that is refreshed
when the app scans at start-up. After any later edit to `desktop/plugin.js` the app must scan
again (⌘K → **Reload desktop plugins**).

Verify without making a call:

```bash
hermes plugins validate plugins/moss-live
```

`Validation passed` with two expected non-blocking warnings (`web_server_chat` private import
and `window.hermesDesktop` raw bridge) is the normal result.

### One profile is not enough

Profiles are separate homes and do not inherit the default home's plugins. Enable and key each
profile that should serve calls. Delegated runs additionally need that profile's own
`API_SERVER_KEY` — see [Troubleshooting](#troubleshooting).

## What you get

| | |
|---|---|
| **Composer control** | One row in the composer's action area: tap to start, tap again to hang up. States: `Listening` · `Thinking` · `Speaking` · `Hermes working · N`, plus the final audio duration. |
| **Live transcript** | Your speech and the model's reply show under the button as text, so a call is readable at a glance. Transcripts are displayed in the UI only — the plugin does not write audio or transcripts to disk. |
| **Real work, delegated** | The model hands current/local tasks to Hermes over the api server and reads the result aloud when it lands. Jobs that need approval do not block the call. |
| **Key stays behind** | Audio relays through the backend; the renderer never sees the credential. |
| **Survives your own clicking** | The call lives outside the React component's lifecycle, so opening a session or switching panes mid-sentence does not end it. |

## Configuration

Every value is read from the environment of the profile serving the call. Credentials are
resolved through Hermes' documented `agent.secret_scope.get_secret` API — the plugin never reads
a `.env` file directly. A variable that is **set but blank** (or is a privacy-placeholder value)
is a refusal, never a silent fall-through. Put them next to the key in the same home's `.env`.

| Key | Default | What it does |
|---|---|---|
| `MOSS_API_KEY` | — | Live credential, server-side only. Required. |
| `MOSS_LIVE_MODEL` | `moss-live-1.1` | Live model id. |
| `MOSS_LIVE_INSTRUCTIONS` | — | Extra persona sentences appended to the built-in instruction. |
| `MOSS_LIVE_HALF_DUPLEX` | off | Stop sending mic while the model speaks; for a speaker that beats echo cancellation. Costs talk-over interruption. |
| `MOSS_LIVE_SESSION_KEY` | unset | Stable memory scope for delegated runs (`X-Hermes-Session-Key`). |
| `MOSS_LIVE_API_SERVER_URL` | `http://127.0.0.1:8642` | The gateway the delegation lane posts runs to. |
| `API_SERVER_KEY` | unset | Bearer key for the delegation lane. Needed only for delegation. |

## The wire protocol

The upstream endpoint is `wss://api.mosi.cn/v1/realtime?model=moss-live-1.1`. The key goes
**only** in the `Authorization: Bearer` handshake header — never in a URL or a log.

1. Open with `attach_session` (`delegation: {type: "client"}`), expect `session_attached`.
2. `session.update` — all settings nest inside a `session` object (`instructions`, `persona`,
   `tools`). A top-level `instructions` is rejected. `persona.name` is set to `Hermes` so the
   model stops introducing itself with its default persona name.
3. `mic_state enabled:true`; upload raw 16 kHz mono PCM16 binary frames (20 ms = 640 B).
4. Downlink: a `response.audio.context` frame carrying `{run_id, turn_id, chunk_id}` precedes
   each binary 48 kHz mono PCM16 chunk.
5. Playback receipts are mandatory — without them the server sends `response.interrupted`
   reason `playback_timeout` and cuts the reply off:
   - `playback.chunk.completed` after a chunk has **actually** finished playing;
   - `playback.completed` only after `audio.done` **and** every announced chunk drained;
   - `playback.stopped` on `response.audio.stop`, carrying `run_id` + `turn_id`;
   - chunks cut off by a stop are suppressed, never acknowledged.
6. `usage` arrives only in `session.closed` after `session.close`: the client sends close and
   keeps the socket up briefly for the receipt.
7. Server-side VAD has no threshold parameter in `session.update`. Speaker echo is handled with
   `echoCancellation` (on) or `MOSS_LIVE_HALF_DUPLEX=1`.

## Delegation

MOSS emits `session.delegation.created` with an objective/purpose/context. The plugin posts the
task to the Hermes api server (`POST /v1/runs`), polls it to a terminal status, then writes the
speakable result back with `session.commentary.append` (`status` in_progress/completed/failed,
`event_id` deduped, content <= 2000 characters).

A finished result is queued, not sent as a one-shot reply: notes wait for a quiet gap in the
model's speech (~1s of silence), go out one at a time, and a note the socket fails to take is
put back at the head of the queue. A call that ends with results still queued logs how many
were left rather than dropping them silently (an unfinished job is recorded in the call's RunBook and reported on the next status). The pool worker never blocks the audio loop.

There is **no keyword** — delegation is a model decision steered by the instruction. Phrases
that trigger it include "let Hermes check…", "ask Hermes", "look this up for me". Jobs needing
approval are never auto-approved; the lane answers with a "please check the Desktop" line and
moves on.

## Troubleshooting

| Symptom | What it means | Fix |
|---|---|---|
| Panel says the key is missing / empty / a placeholder | `resolve_key()` fails closed: blank, `{{…}}` placeholder and absent are all refusals. | Set a real `MOSS_API_KEY` in the home's `.env`. |
| `Hermes work is unavailable` in the lane | No `API_SERVER_KEY` for this profile, or the api server is unreachable. | Put `API_SERVER_KEY` in *that profile's* `.env`; check `8642/health`. |
| `the relay socket failed` | The Desktop WS path was double-prefixed, or the upgrade was refused. | The plugin mints a namespace-relative `/relay` path — if you edited it, restore `mint({path:'/relay', pluginId:'moss-live'})`. Also check the Desktop is authenticated. |
| Model interrupts itself / no mic input | Speaker echo into the mic, or capture tuning too aggressive. | Keep echo cancellation on; try `MOSS_LIVE_HALF_DUPLEX=1`. |
| `response.interrupted reason=playback_failed` | A playback receipt was sent early or a cut-off chunk was acknowledged. | The renderer's playback ledger already guards this — do not replace it with a timer. |
| Edits to `desktop/plugin.js` do nothing | The app copied it at start-up. | Reload desktop plugins (⌘K) or restart Desktop, then compare the two `plugin.js` hashes. |
| Python edits do nothing | The gateway imports the relay once at mount. | Restart the gateway (`hermes gateway restart -y --detach`); a Desktop reload alone does not reload Python. |

## Limits, stated rather than discovered mid-call

- **One browser socket = one upstream session.** There is no process-wide call lock, so a quick
  redial after hanging up never hits "a call is already running".
- **Server-side VAD is not tunable**, and talk-over interruption is only a trade-off of the
  optional half-duplex mode.
- **A Hermes run is slow.** The lane acknowledges immediately and delivers the result later as
  a spoken note; a tool that waits would be a dead microphone.
- **Audio is 48 kHz down / 16 kHz up**, both mono PCM16. Video, wake word and simultaneous
  interpretation are out of scope.
- **Chrome / microphone permissions** are required for the composer control; the CLI, TUI and
  messaging gateways get no microphone.

## Why there is no `pyproject.toml`

Deliberate. Hermes builds a uv workspace out of every plugin that looks buildable, and a
buildable member keeps its declared `[project].name` — so one clone enabled in two profiles
gives `uv lock` *"Two workspace members are both named X"*, which breaks the lockfile and
therefore `hermes update`. With neither `pyproject.toml` nor `python_dependencies`, this plugin
is invisible to the resolver and cannot be blamed for a broken build. Its three runtime imports
(`websockets`, `fastapi`, `httpx`) already ship in the Hermes runtime.

## Development

```
__init__.py                  # register(): fail fast on a missing key, log readiness
moss_live/
  config.py                  # every read, fail-closed; placeholder filtering; status_dict
  relay.py                   # browser socket <-> MOSS socket, playback-ack state machine
  agent_lane.py              # /v1/runs client, worker pool, speakable text
dashboard/plugin_api.py      # GET /status, WS /relay — mounted at /api/plugins/moss-live/
desktop/plugin.js            # the composer control (uncompiled ESM, no JSX)
```

Two rules that are easy to break by accident:

- **The Desktop half is a single uncompiled ESM file.** Only `@hermes/plugin-sdk`, `react` and
  `react/jsx-runtime` resolve; there is no build step and no JSX — everything goes through
  `createElement`. `hermes plugins validate` lints exactly this.
- **Key material never crosses a boundary.** The renderer does not get the key, and errors
  that look like key material are redacted before being sent to the client.

The renderer path — a real microphone, a real speaker, real interruptions — is only provable by
making a call. This README does not claim CI covers it.

## License

MIT — see [LICENSE](LICENSE).
