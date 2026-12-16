"""Hermes CLI entry points. Also usable as python doctor.py ..."""

import argparse
import json
import time

if __package__:
    from . import adaptive_replay, kernels, reference
    from .local_io import executable
    from .media import hermes_stt
    from .screen_capture import CaptureSession, detected
else:
    import adaptive_replay
    import kernels
    import reference
    from local_io import executable
    from media import hermes_stt
    from screen_capture import CaptureSession, detected


def stt_status():
    try:
        from hermes_cli.config import load_config_readonly

        transcriber = hermes_stt()
        config = (load_config_readonly() or {}).get("stt") or {}
        if not transcriber.is_stt_enabled(config):
            return "disabled"
        return transcriber.auto_stt_provider(config) or config.get("provider", "unknown")
    except Exception as exc:
        return f"unavailable ({exc})"


def doctor(backend="auto"):
    status = detected()
    report = dict(capture_candidates=status, Pillow=status["pillow"], stt=stt_status())
    for name in ("ffmpeg", "ffprobe", "yt-dlp"):
        report[name] = executable(name)
    begin = time.perf_counter()
    try:
        path = kernels.build_native()
        kernels._library(path)
        report["native"] = dict(
            path=str(path),
            build_or_load_ms=(time.perf_counter() - begin) * 1000,
            probe_ms=reference.benchmark(count=3)["gate_ms"],
        )
    except Exception as exc:
        report["native"] = dict(fallback="python", error=str(exc))
    capture = CaptureSession(backend)
    try:
        begin = time.perf_counter()
        shot = capture.grab()
        report.update(shot.metadata, capture_ms=(time.perf_counter() - begin) * 1000)
    except Exception as exc:
        report["capture_error"] = str(exc)
    finally:
        capture.close()
    return report


def setup_cli(parser):
    subs = parser.add_subparsers(dest="video_command", required=True)
    subs.add_parser("doctor", help="Probe capture, native build, video tools and STT")
    bench = subs.add_parser("benchmark", help="Check Page 8 and time 200 frames")
    bench.add_argument("--python", action="store_true", help="Use the reference implementation")
    replay = subs.add_parser("replay", help="Report Page 10 acceptance metrics")
    replay.add_argument("bundle")


def run_cli(args, backend="auto", use_native=True):
    if args.video_command == "doctor":
        result = doctor(backend)
    elif args.video_command == "benchmark":
        native = use_native and not args.python
        result = {"page8": reference.check_page8(native), "timing": reference.benchmark(native)}
    else:
        result = adaptive_replay.evaluate(adaptive_replay.load_bundle(args.bundle))
        print("N | M | reduction | compression | F/V | H/K | >=5 ms")
        print(
            " | ".join(
                str(v) if v is not None else "N/A"
                for v in (
                    result["N"],
                    result["M"],
                    result["reduction"],
                    result["compression"],
                    result["false_positive"],
                    result["recall"],
                    result["gate_ms"]["over_5ms"],
                )
            )
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("timing", {}).get("passed", True) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    setup_cli(parser)
    raise SystemExit(run_cli(parser.parse_args()))
