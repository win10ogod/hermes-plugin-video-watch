"""Silent, bounded previews. No player is launched."""

import html
import json
import math
import re
import tempfile
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .grid_overlay import decode, ffmpeg, render
    from .local_io import checked, executable, multi_image_result
else:
    from grid_overlay import decode, ffmpeg, render
    from local_io import checked, executable, multi_image_result

LANGS = ("zh-Hant", "zh-TW", "zh-Hans", "zh", "en")


def safe_file(value):
    if not value:
        raise ValueError("A video path is required")
    path = Path(value).expanduser().resolve()
    try:
        from agent.file_safety import raise_if_read_blocked
    except ModuleNotFoundError as exc:
        if exc.name != "agent":
            raise
    else:
        raise_if_read_blocked(str(path))
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def _seconds(value):
    total = 0.0
    for number in value.replace(",", ".").split(":"):
        total = total * 60 + float(number)
    return total


def captions(data, start, end):
    result = []
    for block in re.split(r"\n\s*\n", data.replace("\r", "")):
        match = re.search(r"(\d[\d:.,]+)\s*-->\s*(\d[\d:.,]+).*?\n(.+)", block, re.S)
        if not match or _seconds(match[2]) <= start or _seconds(match[1]) >= end:
            continue
        text = html.unescape(re.sub("<[^>]*>", "", match[3]))
        for line in text.splitlines():
            if line.strip() and (not result or result[-1] != line.strip()):
                result.append(line.strip())
    return "\n".join(result)[:12000]


def download(url, directory, start, duration, meta):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Provide an HTTP or HTTPS video URL")
    binary = executable("yt-dlp")
    if not binary:
        raise RuntimeError("Install yt-dlp to watch URLs")
    cmd = [
        binary,
        "--ignore-config",
        "--no-playlist",
        "--no-cache-dir",
        "--no-progress",
        "--no-warnings",
    ]
    info = json.loads(
        checked([*cmd, "--skip-download", "--dump-single-json", "--", url], directory, 60)
    )
    meta.update({key: info.get(key) for key in ("title", "duration", "chapters", "uploader")})
    available = set(info.get("subtitles") or {}) | set(info.get("automatic_captions") or {})
    languages = [s for s in LANGS if s in available]
    if languages:
        try:
            checked(
                [
                    *cmd,
                    "--skip-download",
                    "--write-subs",
                    "--write-auto-subs",
                    "--sub-langs",
                    ",".join(languages),
                    "--sub-format",
                    "vtt/best",
                    "--convert-subs",
                    "vtt",
                    "-o",
                    "caption.%(ext)s",
                    "--",
                    url,
                ],
                directory,
                90,
            )
        except Exception as exc:
            meta["warnings"].append(f"Subtitles: {exc}")
        for lang in languages:
            path = directory / f"caption.{lang}.vtt"
            if path.exists():
                meta["captions"][lang] = captions(
                    path.read_text("utf-8", errors="replace"), start, start + duration
                )
    checked(
        [
            *cmd,
            "--download-sections",
            f"*{start}-{start + duration}",
            "--force-keyframes-at-cuts",
            "-f",
            "bv*[height<=1080]+ba/b[height<=1080]/b",
            "-o",
            "preview.%(ext)s",
            "--",
            url,
        ],
        directory,
        600,
    )
    files = [p for p in directory.glob("preview.*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise RuntimeError("yt-dlp produced no preview")
    return max(files, key=lambda p: p.stat().st_size)


def probe(path):
    binary = executable("ffprobe")
    if not binary:
        return {}
    return json.loads(
        checked(
            [
                binary,
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-show_format",
                "-show_chapters",
                "-show_streams",
                "-of",
                "json",
                path,
            ]
        )
    )


def embedded_captions(path, streams, start, duration, meta):
    """Read only text subtitle streams, preserving cues which began before the clip."""
    aliases = {
        "eng": "en",
        "zho": "zh",
        "chi": "zh",
        "zh-cn": "zh-Hans",
        "zh-hans": "zh-Hans",
        "zh-hant": "zh-Hant",
        "zh-tw": "zh-TW",
    }
    for stream in streams:
        if stream.get("codec_type") != "subtitle":
            continue
        code = stream.get("tags", {}).get("language", "und").lower()
        lang = aliases.get(code, code)
        if lang in meta["captions"] or lang not in (*LANGS, "und"):
            continue
        try:
            data = checked(
                [
                    ffmpeg(),
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    path,
                    "-map",
                    f"0:{int(stream['index'])}",
                    "-t",
                    start + duration,
                    "-f",
                    "webvtt",
                    "-",
                ],
                timeout=60,
            )
            text = captions(data.decode("utf-8", "replace"), start, start + duration)
            if text:
                meta["captions"][lang] = text
        except Exception as exc:
            meta["warnings"].append(f"Subtitle {lang}: {exc}")


def hermes_stt():
    """Resolve optional Hermes speech support across the transcription_tools move."""
    for module in ("speech.transcription.transcriber", "tools.transcription_tools"):
        try:
            provider = import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name and not (module == exc.name or module.startswith(exc.name + ".")):
                raise
            continue
        if callable(getattr(provider, "transcribe_audio", None)):
            return provider
    raise RuntimeError("Hermes transcription support is not installed")


def transcribe(path, wav, start, duration):
    provider = hermes_stt()
    checked(
        [
            ffmpeg(),
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-ss",
            start,
            "-i",
            path,
            "-t",
            duration,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            wav,
        ],
        timeout=120,
    )
    result = provider.transcribe_audio(str(wav))
    text = result.get("transcript") or result.get("text")
    if not result.get("success", True) or not text:
        raise RuntimeError(result.get("error") or "No speech recognized")
    return text


def watch_media(args, source, count, duration, max_dim):
    start = float(args.get("start_sec", 0))
    if start < 0 or not math.isfinite(start):
        raise ValueError("Invalid start_sec")
    meta = dict(source=source, start_sec=start, warnings=[], captions={}, frame_timestamps=[])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if source == "url":
            path = download(args.get("url", ""), directory, start, duration, meta)
            offset = 0
        else:
            path = safe_file(args.get("path"))
            offset = start
        info = {}
        try:
            info = probe(path)
            length = float(info.get("format", {}).get("duration") or 0)
            if source == "file":
                meta.update(
                    duration=length or None, chapters=info.get("chapters", []), title=path.name
                )
            if length > 0:
                duration = min(duration, length - offset)
        except Exception as exc:
            meta["warnings"].append(f"ffprobe: {exc}")
        if duration <= 0:
            raise ValueError("start_sec is beyond the video")
        embedded_captions(path, info.get("streams", []), offset, duration, meta)
        images = []
        for i in range(count):
            elapsed = duration * i / count
            data = checked(
                [
                    ffmpeg(),
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-ss",
                    offset + elapsed,
                    "-i",
                    path,
                    "-an",
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale=w='min({max_dim},iw)':h='min({max_dim},ih)':force_original_aspect_ratio=decrease",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-",
                ],
                timeout=60,
            )
            if not data:
                break
            stamp = round(start + elapsed, 3)
            images.append(render(decode(data), max_dim, stamp))
            meta["frame_timestamps"].append(stamp)
        if not images:
            raise ValueError("No decodable video frames in this range")
        if args.get("transcribe", False):
            try:
                meta["transcript"] = transcribe(path, directory / "audio.wav", offset, duration)
            except Exception as exc:
                meta["warnings"].append(f"STT unavailable: {exc}")
        return multi_image_result(
            images, submitted_frames=len(images), duration_sec=duration, **meta
        )
