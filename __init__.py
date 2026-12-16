"""Video Watch plugin entry point."""

from . import doctor, frame_window
from .local_io import tool_handler
from .video_watch import (
    SCHEMA,
    close_session,
    get_session_sampler,
    notify_action_done,
    watch_video,
)

__all__ = ["register", "get_session_sampler", "notify_action_done"]


def register(ctx):
    defaults = dict(
        capture_backend="auto",
        default_profile="default",
        max_recent_tool_images=12,
        use_native_accelerator=True,
        rois={},
        masks=[],
    )
    config = {key: ctx.get_config(key, value) for key, value in defaults.items()}

    def run(args, **context):
        return watch_video(args, config=config, **context)

    def middleware(request, **context):
        updated = frame_window.prune(request, config["max_recent_tool_images"])
        if updated is not request:
            return dict(request=updated, source="video-watch", reason="tool image window")

    def command(args):
        return doctor.run_cli(args, config["capture_backend"], config["use_native_accelerator"])

    ctx.register_tool(
        name="watch_video", toolset="video_watch", schema=SCHEMA, handler=tool_handler(run)
    )
    ctx.register_middleware("llm_request", middleware)
    for hook in ("on_session_finalize", "on_session_reset", "on_session_delete"):
        ctx.register_hook(hook, close_session)
    ctx.register_cli_command(
        name="video-watch",
        help="Inspect and verify video sampling",
        setup_fn=doctor.setup_cli,
        handler_fn=command,
    )
