# Think

Think is a Windows 11 desktop assistant for English and Hinglish. Hold Right Ctrl, speak, then release. Press **Esc** or use **Stop** to cancel. Keep the desktop visible and supervise actions.

## Windows installer

Run dist/ThinkSetup.exe for a per-user x64 installation. It bundles Python 3.12 and the locked packages, requires the Windows .NET Framework, and uses the current user's LocalAppData/Programs/Think directory. It creates a desktop shortcut when that name is available. It does not include your .env, settings, task database, models or logs. The unsigned installer refuses to overwrite an existing install. Back up local data and move an old installation aside before installing an update. Remove the shortcut and installed directory to uninstall after backing up data.

For a source build run .venv/Scripts/python.exe packaging_win/build.py from a clean Windows environment prepared with the locked packages. The generated executable stays under dist. Downloadable models may require network access on first use. No system Python installation is required on the destination machine.

## Source setup

Use Python 3.12 on Windows and run the following from the project folder in PowerShell.

~~~powershell
.\Install-Think.ps1
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe main.py --dry-run --window-only
~~~

The installer creates a virtual environment if needed, installs the pinned Windows dependencies and runs pip check. Add -Desktop or -Startup to create a shortcut in the corresponding Windows folder. Existing shortcuts are preserved. Keep the project folder in place. Delete the shortcuts manually to remove them.

For normal operation double-click Think.cmd or run the following.

~~~powershell
.\.venv\Scripts\python.exe main.py --window-only
~~~

Set keys in the local .env file for the providers you want to use. The vision agent needs at least one configured provider. Gemini, Groq and OpenRouter can receive requests when configured, including during fallback. Provider quotas, data practices and costs depend on the account. Check your account settings before use. A Groq key also enables cloud transcription. Local Whisper loads on demand and may need a model download.

## Controls

| Option | Behavior |
|---|---|
| --private | Use cached local Whisper and Windows speech. Only local launcher commands are available. Cloud inference, domain launches, task learning and debug logs are disabled. Applications you launch can still access the internet. |
| --window-only | Capture the foreground window rectangle, including any overlapping content. The default capture covers the primary monitor. |
| --dry-run | Preview the first planned action. Speech and screenshots can still go to cloud providers. |
| --no-save | Skip new task and phrase saves. Existing tasks can run and update usage counters. |
| --mute | Disable speech output. |
| --auto-listen | Open a five-second microphone window after a spoken clarification. Otherwise hold Right Ctrl to reply within 45 seconds. |
| --wake-phrase "Hey Think" | Enable continuous local Windows speech recognition on the default microphone. After detection a five-second recording goes through the normal speech pipeline, which can use Groq. False triggers are possible. Requires a compatible Windows speech recognizer. |
| --debug-logs | Write sensitive screenshots, requests and tool arguments under logs. There is no automatic deletion. |
| --list-tasks | Print the local task inventory and exit. |
| --no-gui | Run in a terminal. Type y to approve a confirmation. |
| --help | List provider, model, microphone and voice overrides. |

The tray Settings dialog persists the voice, rate, spoken replies, foreground capture, follow-up recording and learning options in settings.json. Diagnostics and recovery shows CPU usage, current and peak working set, request duration and execution phases. It also offers Stop, a SQLite integrity check, and clearing recent conversation and speech cache. Learned tasks shows step counts, previous versions, restore, enable/disable and deletion. Restoring creates an undo revision. Say pause or resume during execution. Pause takes effect at cooperative checkpoints. Esc is the fastest way to cancel. A network request already in flight may finish. Neither Stop nor Cancel undoes actions already performed.

## How execution works

1. The instant router checks stop commands, installed apps, PATH and domains.
2. SQLite stores approved tasks and phrase mappings. Semantic matches require approval. Missing values, changed windows and unsupported legacy steps can block replay. Relearn legacy tasks after disabling them in the tray. Foreground steps require a matching executable path and title. Legacy steps missing these fields are skipped by routing. A proposed AI repair needs approval before use and a separate approval to save it after successful replay. Partial recovery requires approval. It blocks several repeated input patterns but can still misinterpret equivalent actions. Exact active duplicates are consolidated on normal startup. Different procedures with the same label remain separate.
3. The vision agent receives a marked screenshot and UI labels. It executes at most one tool per observation. A focus check and a visual comparison guard pointer targets. These checks can reject animated or changing content. They cannot establish that every action is safe.
4. Each AI input and launch requires approval. A separate read-only vision pass checks visible evidence after an AI action sequence. It can use the same model and can be wrong. Replay asks you to confirm the result. Instant launches report dispatch only. Review prompts carefully. Avoid sensitive applications. Window titles and pixel checks cannot prove that a message was delivered, a setting persisted or a transaction succeeded.

5. The assistant keeps up to four recent conversation turns for two minutes in memory for reference resolution. The latest clarification can be answered for 45 seconds. Stop invalidates prior context. In cloud mode recent exchanges can be included with subsequent AI requests. Neural speech streams decoded MP3 frames to the output device and caches up to 16 short utterances in memory. Private mode uses Windows speech.

## Data and troubleshooting

Keep .env, voicepilot.db and logs private. The database can contain exact phrases, window titles and typed values. Back it up while Think is closed before upgrading. The schema adds revision history for updates to saved steps. Old screenshots are retained until manually removed. Console output can include sensitive text even with file logging disabled.

If local speech fails in private mode, provision the selected faster-whisper model in the local cache first. If a browser title changes and replay stops, inspect the current window before retrying. Use terminal mode to see timings and provider failures.

## Testing

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
~~~

For a manual smoke test, start muted in dry-run mode, try a local app launch, and check Esc during a request. Then use an empty test document for focus changes and cancellation. Check your actual DPI, monitors, voice recognizer and provider configuration before relying on automation.
