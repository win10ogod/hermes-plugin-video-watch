# Video Watch

An MIT-licensed standalone plugin for Hermes ≥ 1.0.4. The `video_watch` toolset adds one tool, `watch_video`. It returns a text summary, metadata and ordered JPEGs. Screen polling is adaptive by default. Files and URLs are sampled silently, without opening a player.

## Install and check

Put this directory under your active Hermes home as `plugins/video-watch/`, with `plugin.yaml` directly inside it. In the same profile run

```sh
hermes plugins enable video-watch
hermes video-watch doctor
hermes video-watch benchmark
hermes video-watch replay recording.jsonl
```

Restart any existing Hermes session after enabling the plugin. The CLI runs in the local Hermes process. From a checkout, `python doctor.py` accepts the same three subcommands. Use `python doctor.py benchmark --python` for the reference implementation.

Python 3.10+ and the standard library suffice for the engine. Install optional packages into the environment that runs the plugin. For example, `python -m pip install Pillow mss` enables in-process image rendering and screen capture. Install FFmpeg and ffprobe on PATH for videos, and yt-dlp for URLs. Without Pillow, screen image conversion uses FFmpeg with PNG, JPEG, drawtext and drawbox support.

| Platform | Capture options and prerequisites | Optional native build |
| --- | --- | --- |
| macOS | Grant Screen Recording permission to the capturing process. Native capture uses screencapture. CuaDriver can also run from Applications. | clang or cc, dylib |
| Linux | Use a graphical session. Native capture tries grim, scrot, ImageMagick import and FFmpeg x11grab. Wayland support depends on the compositor and permissions. | cc, gcc or clang, so |
| Windows | Use an interactive desktop. Pillow ImageGrab, MSS or PowerShell CopyFromScreen can capture it. | MSVC Developer shell, clang or MinGW gcc, dll |

Auto detection tries Kiseki, Cua Driver, MSS, Pillow and native capture in order. The [Cua Driver desktop API](https://cua.ai/docs/cua-driver/reference/mcp-tools/apps-windows-and-screen) needs permission for a full desktop snapshot. Doctor **takes and discards a live screenshot** and reports tool paths, STT configuration, backend geometry, build/load time and sample timings.

The CUA backend reuses one `cua-driver mcp` process per capture session. Kiseki also tries this when its direct screenshot is denied or unsupported. If MCP is unavailable or fails, the session uses `cua-driver call` or `kiseki background cua call` for subsequent captures. Set `VIDEO_WATCH_DISABLE_MCP=1` to skip MCP.

## Watch examples

Pass one JSON object to `watch_video`.

```json
{"duration_sec": 6, "frames": 6, "grid": true, "profile": "default"}
```

```json
{"source":"screen","crop":{"x":100,"y":80,"width":800,"height":600},"adaptive":false,"frames":4,"stop_on_idle":true}
```

```json
{"path":"demo.mp4","start_sec":15,"duration_sec":20,"frames":5,"transcribe":true}
```

```json
{"url":"https://example.org/demo.mp4","duration_sec":30,"frames":6}
```

- Source defaults to screen. A URL or path selects the corresponding media mode. Frames range from 2 to 12 (default 6), maximum dimension from 512 to 1568 (default 1024), and duration from 0.5 to 60 seconds for screens or 600 seconds for media (default 6).
- Screen captures are judged before encoding. The frame count caps returned images. Sparse activity can yield a single frame. The grid option reserves a first observation and adds a 100-pixel grid with labels every 200 pixels to the last observation. Timestamps on earlier images are relative to the first capture. Crops and grid labels use original screenshot pixels. Driver-reported screen size and scale are included when available. Pixel-only backends use scale 1.
- The tool polls at intervals of up to 200 ms, waking earlier for deadlines. It spreads ordinary observations across the requested interval. Mandatory evidence can fill the cap early. `stop_on_change` ends on a detected change and `stop_on_idle` after three quiet checks. Raw mode uses evenly spaced snapshots. `motion_scores` covers source checks, while `frame_reasons`, `action_ids`, `historical` and `frame_timestamps` describe returned frames. `playing_detected` means at least two moving checks and is a heuristic.
- URL mode asks yt-dlp for metadata, chapters, a trimmed preview and available zh-Hant, zh-TW, zh-Hans, zh and en subtitles. Local files can also provide embedded text captions through ffprobe and FFmpeg. Video badges show requested offsets into the original media. With `transcribe` enabled, FFmpeg extracts a mono 16 kHz WAV. Hermes chooses the STT provider, which may send audio to a remote service. The optional adapter resolves `speech.transcription.transcriber.transcribe_audio` and the earlier `tools.transcription_tools` path at runtime. The dispatcher is outside the published Hermes plugin API. If unavailable, the result includes a warning and retains images and captions.
- Use trusted media sources. Local paths are checked through Hermes file safety. Temporary media is removed after each call. Screenshots go into model context. **Ignore masks only affect scoring** and provide no redaction. Use cropping to exclude sensitive areas. The middleware limits tool images per outgoing Chat Completions or Responses request, preserves user uploads and leaves saved history intact.

## Configuration

Example in the active profile's `config.yaml`. The first four values are the defaults.

```yaml
plugins:
  entries:
    video-watch:
      settings:
        capture_backend: auto
        default_profile: default
        max_recent_tool_images: 12
        use_native_accelerator: true
        rois:
          center: {rect: [0.33, 0.33, 0.67, 0.67], w: 1.2, theta: 0.30}
        masks:
          - [0.90, 0, 1, 0.08]
```

Choose `auto`, `kiseki`, `cua`, `mss`, `pillow` or `native`. Set `max_recent_tool_images` to 0 to disable pruning. Native acceleration compiles the bundled C99 source into a SHA-256-tagged library in plugin data storage. Outside Hermes it uses a process-local temporary directory. Missing compilers or library load failures select Python. No binary download is needed.

## Adaptive Frame Sampling 1.0

The default layout tracks the scene and center. The FPS preset adds a lower-left HP bar, three skill slots, a central popup, crosshair exclusion and an ignored top-right clock. The honkai3 layout moves HP to the lower center and skills to the lower right. These are starting coordinates for calibration. No game assets or templates are bundled.

The screen loop removes symmetric black borders for judgment. Rectangles are normalized, top-left, left/top inclusive and right/bottom exclusive. A bitmap mask is a mapping with `width`, `height` and a row-major `bitmap` array where nonzero pixels are ignored. Masks apply to every channel. A weight of zero disables a channel. Override `ignore` or set it to null to remove a preset mask.

For threshold calibration, pass a preset ROI and independent idle measurements to `regions.calibrate(roi, idle_d)`. It returns a trial threshold of at least 1.1 × weight × the 99.5th percentile. Freeze the settings before evaluating annotated footage.

The sampler compares 192×108 luma against the previous valid source and the last fresh accepted observation. Population contrast-structure scores use 8×6 blocks with at least 24 shared valid pixels. The second-largest score in each 2×2 neighborhood suppresses isolated changes. Two-level camera search compensates the center for motion. During fast turns a strong local residual can immediately preserve evidence. Weaker changes are checked again against the saved background. HUD patches retain RGB. Pass `templates={"popup": rgb_bytes, "skills.0": slot_bytes}` to `AdaptiveSampler` for calibrated 64×32 popup and 40×40 slot edges. Without templates the sampler checks local structure. Supply `hp_anchor(patch)` and `hp_predicate(r, g, b)` for game-specific bar detection.

### Controller integration

Use the **loaded plugin's** public `get_session_sampler(session_id)` and `notify_action_done(session_id, action_id, t_done)`. Use one monotonic millisecond clock. Reserve with `sampler.reserve_action(action_id)` before input and defer another action while it returns false. Notify after the last input. The first live capture at or after completion + 80 ms is mandatory even with identical pixels. The screen tool samples only during a watch call. Applications driving a continuous source can instead run the event loop directly.

```python
from adaptive_sampler import AdaptiveSampler

sampler = AdaptiveSampler(profile="fps", gap_threshold_ms=50, freshness_ms=150)
item = sampler.on_frame(bytes([100]) * (192 * 108), 0, frame_id=1)
if item:
    sampler.on_accept(item, 0)  # simulate immediate successful receipt
```

For live use, provide packed `(rgb, width, height)`, a unique frame ID, `layout_id` and optionally a pinned payload. Continue feeding frames while busy. Drive `on_timer(now_ms, request_live_snapshot_once)` independently. Use real capture times, optionally passing the original `present_ms`. Call `on_reject` after failure and `on_model_available` to drain. One in-flight request, one action, two critical frames, a replaceable visual and a heartbeat flag bound retained evidence. Only fresh acceptance moves the baseline. The synchronous tool accepts at successful JPEG inclusion in the result. Controllers with model acknowledgments should call `on_accept` at actual receipt. The screen polling gap threshold is 500 ms. The standalone default is 50 ms.

### Verification and replay

```sh
python3 -m unittest discover -s tests -p "test_*.py" -v
```

The full verification suite requires a C compiler and FFmpeg for media tests. Page 8 checks the 16-vote eight-pixel shift, inverted marker (R 0.8755, q 0.4831%, score 3.5021), flash, checkerboards, HP drain, heartbeat and action clocks. Benchmark measures the first and subsequent gates on 200 synthetic 384×216 RGB frames using the FPS layout. It reports nearest-rank P50, P95, P99, maximum and count ≥5 ms. Compilation, source generation, screenshot acquisition, JPEG encoding and inference are outside this synthetic gate. Real capture performance and game recall require separate measurements.

Replay accepts a JSON object with `frames`, `actions`, `events`, `samples` and `review` arrays or JSONL with one tagged record per line. Use the fields in `adaptive_replay.py` and a common clock. For example

```jsonl
{"type":"frame","frame_id":1,"pts_ms":0,"capture_ms":100,"source_gap":false,"scene":"menu"}
{"type":"action","action_id":"a","done_ms":20,"due_ms":100,"expected_state":"menu"}
{"type":"event","event_id":"open","class":"popup","roi":"popup","first_visible_ms":90,"last_visible_ms":140,"submit_deadline_ms":180,"decision_deadline_ms":250,"severity":"critical"}
{"type":"sample","frame_id":1,"reason_bits":["ACTION_FEEDBACK","POPUP_ON"],"action_ids":["a"],"gate_ms":1.4,"enqueue_ms":102,"submit_ms":105,"reply_ms":160}
{"type":"review","frame_id":1,"visible_event_ids":["open"],"useful":true,"reviewer":"review-1"}
```

Include a timing sample for **every** source frame. Supply `score_by_roi`, `cooldown_ms`, `model_busy` and `drop_reason` for miss diagnostics. Mark extra snapshots with `snapshot: true`. The calculator counts unique received frames M against decodable frames N, reduction 1−M/N, compression N/M, reviewed waste F/V for visual-only submissions and on-time event recall H/K. A hit needs visible evidence, capture within the annotated interval and timely submission. Late replies are tracked separately. Undefined ratios are null. Annotate the original footage independently before reviewing the selected frames.

## 繁體中文概覽

Video Watch 是採用 MIT 授權的 Hermes 獨立外掛，支援 macOS、Linux 與 Windows。把目錄放到目前 Hermes 設定檔的 `plugins/video-watch/`，執行 `hermes plugins enable video-watch` 後重新啟動工作階段。使用 `hermes video-watch doctor` 檢查擷取權限、編譯器、影像工具與語音辨識設定。檢查時會實際擷取一次桌面並丟棄。

- **桌面觀察**　呼叫 `watch_video`，預設觀察 6 秒、最多傳回 6 張。以 `crop` 限制擷取範圍，`grid: true` 會保留首幀並在末幀畫上座標格線。遮罩只影響判斷，送給模型的圖片仍看得到遮罩內的內容。
- **靜音影片**　提供 `url` 或 `path`，搭配 `start_sec` 和 `duration_sec` 選取片段。影片需要 FFmpeg，網址另需 yt-dlp。可取得章節和中英文字幕。設定 `transcribe: true` 時沿用 Hermes 的語音辨識服務，若失敗仍保留圖片與字幕。雲端服務可能會收到音訊。
- **動態抽幀 1.0**　逐幀比較前一張有效來源與最近接受的新鮮觀測，補償鏡頭位移並檢查中央局部變化。動作完成 80 毫秒後保留第一張合格畫面，一般變化冷卻 120 毫秒，心跳間隔 2.5 秒。可選 `default`、`fps`、`honkai3`，或依上方 YAML 自訂區域與遮罩。將 `max_recent_tool_images` 設為 0 可停用工具圖片裁剪。
- **驗算與回放**　`hermes video-watch benchmark` 執行第 8 頁的三組合成驗算及 200 幀計時。使用 `hermes video-watch replay recording.jsonl` 分析第 9 至 10 頁的時間戳記、人工標註、減幀率、壓縮倍數、誤觸率、召回率與逐筆漏失。實機表現須另以實際擷取資料驗收。
