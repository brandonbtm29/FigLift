# AI labels and FigLift workers

AI labels are **optional**. With them off (the default) FigLift reads the numbers as always (Read axes, Find
series, Trace a curve, clicking points), and you type each figure's axis titles, units and series names in the
Figure tab. With them on, *Auto tab > Names and units > Suggest names and units* asks a local vision model to
read the figure; you check the suggestion and press Apply. Numbers never come from the model.

Models run only on your own computers: the **workers** listed in *Settings > AI labels*, tried in order, then
(if ticked) this computer's own Ollama. A computer that is busy (by default: QuantaBench's `lmp`, `crest`,
`xtb` or `psi4` running, or another figure being labelled) passes the figure to the next one. So NOVA can do
the work while it is free, and the MacBook takes over while QuantaBench uses NOVA.

## What each computer needs

1. **Ollama** with a vision model. The 2026-11-21 test on 23 real panels put `gemma4:12b` first (18/23 names
   and units right, ~4 s per panel on an M3 Max), then `qwen3-vl:8b` (12/23) and `qwen3-vl:4b` (11/23):

   ```
   ollama pull gemma4:12b
   ```

   Ollama stays on `127.0.0.1`: the worker talks to it locally, and only the worker is reachable from the
   other computers.
2. **Tailscale**, logged in. The worker listens on the computer's Tailscale address (100.x) only.
3. **FigLift** with its settings in the synced folder (`settings_location.json`), so every computer shares
   the worker list and the worker token. Every computer that shares the settings folder needs FigLift 0.4.0
   or newer: 0.3.x deletes the worker list and the token whenever it saves its settings.

## Settings > AI labels

- Tick *Suggest axis titles, units and series names with a local AI model*.
- *Your other computers*, one per line, tried in order, e.g.

  ```
  NOVA = http://btm-nova.<your-tailnet>.ts.net:8766
  MacBook = http://brandons-macbook-pro.<your-tailnet>.ts.net:8766
  ```

  A computer may list itself: its worker is then used like the others'.
- *Then this computer's own Ollama*: the last resort, without a worker.
- *Check computers* shows which are free now and why the others aren't. Same from a terminal:
  `figlift-cli ai status`.
- The **worker token** is made by the first `figlift-cli worker` start and stored in `settings.json` (synced).
  It is never shown; clear `ai.token` in `settings.json` to have a new one made.
- Busy rule: `ai.busy_processes` in `settings.json` (default `["lmp", "crest", "xtb", "psi4"]`, matched by
  process name or name prefix).

## Setup on Windows (NOVA)

1. **Firewall rule** (PowerShell as administrator, once). It allows the worker port only on the Tailscale
   interface and only from tailnet addresses:

   ```powershell
   New-NetFirewallRule -DisplayName "FigLift worker (Tailscale)" -Direction Inbound -Action Allow `
     -Protocol TCP -LocalPort 8766 -InterfaceAlias "Tailscale" -RemoteAddress 100.64.0.0/10 -Profile Any
   ```

   Create it before the first start. If Windows still asks whether Python may accept connections, choose
   **Allow** (Cancel creates block rules for python.exe, and block rules beat allow rules).
2. **First start, by hand** (makes the token):

   ```powershell
   cd "$HOME\GitHub Projects\FigLift"
   .venv\Scripts\figlift-cli worker
   ```

   It prints `FigLift worker 0.4.0 on http://100.x.y.z:8766 for btm-nova; Ollama ...; models: ...`. Ctrl+C stops it.
3. **Start at login** (no console window; log in `%LOCALAPPDATA%\FigLift\logs\worker.log`):

   ```powershell
   $repo = "$HOME\GitHub Projects\FigLift"
   $action = New-ScheduledTaskAction -Execute "$repo\.venv\Scripts\pythonw.exe" `
     -Argument "-m figlift.cli worker" -WorkingDirectory $repo
   $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
   $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
     -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
     -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
   Register-ScheduledTask -TaskName "FigLift worker" -Action $action -Trigger $trigger -Settings $settings `
     -Description "figlift-cli worker on the Tailscale address (docs/WORKER.md)"
   ```

   `-ExecutionTimeLimit 0` matters: the default (3 days) would end the worker. `Stop-ScheduledTask "FigLift
   worker"` / `Start-ScheduledTask "FigLift worker"`; remove it with `Unregister-ScheduledTask "FigLift worker"`.
   At login Tailscale may not be up yet: the worker keeps trying until it is, and says so in `worker.log`.
   Windows doesn't restart the task when the worker stops with an error (the port in use, say): if the other
   computers say NOVA is "not reachable", read `worker.log`, then `Start-ScheduledTask "FigLift worker"`.

## Setup on the MacBook

1. **Firewall:** if the macOS firewall is on, the first start asks whether Python may accept incoming
   connections: choose Allow. Tailscale's ACLs must allow tcp:8766 between your devices (the default policy does).
2. **First start, by hand** (after SyncThing has brought `settings.json` with the token):

   ```bash
   ~/.venvs/figlift/bin/figlift-cli worker
   ```

3. **Start at login** with a LaunchAgent (restarts it if it crashes):

   ```bash
   REPO="$HOME/GitHub Projects/FigLift"
   mkdir -p "$HOME/Library/Logs/FigLift"
   cat > "$HOME/Library/LaunchAgents/io.github.brandonbtm29.figlift-worker.plist" <<EOF
   <?xml version="1.0" encoding="UTF-8"?>
   <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
   <plist version="1.0"><dict>
     <key>Label</key><string>io.github.brandonbtm29.figlift-worker</string>
     <key>ProgramArguments</key><array>
       <string>$HOME/.venvs/figlift/bin/python</string><string>-m</string><string>figlift.cli</string><string>worker</string>
     </array>
     <key>WorkingDirectory</key><string>$REPO</string>
     <key>EnvironmentVariables</key><dict>
       <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
     </dict>
     <key>RunAtLoad</key><true/>
     <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
     <key>ThrottleInterval</key><integer>30</integer>
     <key>StandardOutPath</key><string>$HOME/Library/Logs/FigLift/worker-stdout.log</string>
     <key>StandardErrorPath</key><string>$HOME/Library/Logs/FigLift/worker-stdout.log</string>
   </dict></plist>
   EOF
   launchctl bootstrap gui/$(id -u) "$HOME/Library/LaunchAgents/io.github.brandonbtm29.figlift-worker.plist"
   ```

   Stop it with `launchctl bootout gui/$(id -u)/io.github.brandonbtm29.figlift-worker`. At login Tailscale may
   not be up yet: the worker keeps trying until it is (`--tailscale-wait SECONDS` makes it give up instead).
   A sleeping Mac doesn't answer; FigLift then moves on to the next computer.

## API (version 1)

Every request needs `Authorization: Bearer <settings.ai.token>`.

```
GET  /v1/status   {"api": 1, "computer", "figlift", "ollama", "models": [...], "busy": bool, "why": str}
POST /v1/label    {"image_png_b64", "caption", "text_in_box", "model"}  ->  200 the proposal
                  409 {"busy": true, "why"} | 400 bad request | 401 token | 502 the model failed
```

## Safety

- Listens on the Tailscale address (or `--bind localhost`) only; an every-network address (0.0.0.0, ::) is
  refused unless `--allow-any-address` is given. On Windows the port is bound exclusively.
- Constant-time token check; requests are size-limited (12 MB) and validated (a PNG, short texts, a model
  name); the model's answer is cleaned to six text fields before it leaves the worker.
- One figure at a time; a second request while one runs gets 409 (busy) and FigLift tries the next computer.
- Nothing is stored: the figure crop exists only for the request. Logs: `%LOCALAPPDATA%\FigLift\logs\worker.log`
  or `~/Library/Logs/FigLift/worker.log` (one line per label).
