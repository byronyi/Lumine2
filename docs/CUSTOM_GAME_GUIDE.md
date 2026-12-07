# Adding a Custom Game

<p><strong>English</strong> · <a href="CUSTOM_GAME_GUIDE.zh-CN.md">简体中文</a></p>

Lumine 2 generalizes zero-shot to many 3D PC games it never saw during training. Adding a new game only requires a game prompt file and a few runtime checks—no retraining is needed.

---

## 1. Create a Game Prompt File

Copy one of the built-in templates in [`client/prompts/games/`](../client/prompts/games/) to match your game's UI language:

- **English UI** (recommended with [`Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN)): copy `cyberpunk_2077_en.txt` to `client/prompts/games/<your_game>_en.txt`.
- **Chinese UI** (recommended with [`Lumine2`](https://huggingface.co/LumineResearch/Lumine2)): copy `cyberpunk_2077_cn.txt` to `client/prompts/games/<your_game>_cn.txt`.

> [!NOTE]
> Filenames ending in `_en` automatically pair with English mode templates in `client/prompts/modes/`. Keep the top sections (**Output format**, **Instructions**, **Valid key names**, **Key constraints**) unchanged so the action parser stays aligned.

### Edit Only the Game-Specific Sections

1. **`**Current game**`**: exact game title.
2. **`**Basic controls for the current game**`**: list the game's actual controls grouped by category (movement, combat, interaction, menus).
   - **Use only canonical key names** from the 85-key vocabulary:
     - Number keys: `Zero`, `One`, `Two`, ..., `Nine` (**not** `0`, `1`, `2`).
     - Mouse buttons: `LB`, `RB`, `MB` (**not** `LMB`, `RMB`, `MMB`).
     - Scroll wheel: `wheel>0` (scroll up) / `wheel<0` (scroll down).
   - Match the game's **in-game key bindings**; remove controls you do not want the agent to press (for example, quick-load or console keys).
3. **Optional short gameplay tips**: 3–6 concise bullet points describing core HUD cues, objective markers, or mechanics specific to that game (keep it brief so it does not consume context budget).

---

## 2. Register Defaults in `client/config.json` (Optional)

You can pass `--game`, `--process-name`, and `--instruction` on the CLI, or store per-game defaults under `games` in [`client/config.json`](../client/config.json):

```json
{
  "games": {
    "my_game_en": {
      "process_name": "MyGame.exe",
      "instruction": "Follow the objective marker and progress through the main story",
      "handoff_release_keys": ["W", "A", "S", "D"]
    }
  }
}
```

### Writing a Good `instruction`

- **Be concrete and progress-oriented**: *"Follow the objective marker on the HUD and progress through the main quest"* works better than vague instructions like *"Have fun"*.
- **Match languages**: use an English instruction with an `_en` prompt and English game UI (with `Lumine2-EN`), or Chinese across all three (with `Lumine2`).
- **Avoid hard-coding multi-page walkthroughs** into `--instruction`; keep it to 1–2 sentences describing the active objective.

---

## 3. Windows & In-Game Checklist (Critical)

Before launching Client, verify every item below:

| Setting | Required Value | Why It Matters |
|---|---|---|
| **Game resolution** | `1920×1080` (1080p) | Matches training aspect ratio and UI scale before 720p downsampling |
| **Window mode** | Borderless Windowed or Fullscreen | Ensures clean capture and reliable focus detection |
| **Windows display scaling** | `100%` | Prevents cursor/capture coordinate mismatches |
| **Windows pointer speed** | Default (middle notch) | Matches relative `dx`/`dy` calibration |
| **Enhance pointer precision** | **OFF** | Speed-dependent mouse acceleration causes severe GUI overshoot and erratic camera turns |
| **In-game mouse sensitivity** | Default (no raw-input anomalies / inverted Y) | Keeps camera turn magnitude calibrated |
| **In-game UI language** | English or Chinese | Matches Lumine 2's training and reasoning languages |

> [!TIP]
> **First-person & camera-locked games (FPS / TPS):** If the agent spins too fast or too slowly during camera turns, adjust the **in-game mouse sensitivity** slightly rather than changing Windows pointer speed, and verify **Enhance pointer precision** is Off.

---

## 4. Launch and Verify

Start Server first, enter a playable scene in the game, and run Client from `client/`:

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --game "my_game_en" `
  --process-name "MyGame.exe" `
  --instruction "Follow the objective marker and progress through the main story" `
  --start-delay 5 `
  --max-steps 200 `
  --execution-data-path "execution_data/my_game_test1.jsonl"
```

Press **Ctrl+F12** (global hotkey) or **Ctrl+C** in the terminal to stop at any time.

### Quick Debugging via Execution Logs

Inspect `client/execution_data/my_game_test1.jsonl` after a short 200-step test:

- **`inference_latency_ms`**: should stay below `200 ms` on routine action turns. If higher, see the [Hardware Support Matrix](../README.md#hardware-matrix) or consider [opt-in adaptive movement handoff](../client/docs/CONFIGURATION.md#adaptive-handoff).
- **`thought`**: check whether the model is reading the HUD and objective correctly; if it misinterprets a mechanic or key, refine the controls/tips in your game prompt.
- **`action_status` / `error`**: `invalid_action` indicates a key-name format issue in the prompt (check `One`–`Nine` and `LB`/`RB`/`MB`); focus/capture errors indicate `--process-name` mismatch or a protected/exclusive display mode.
