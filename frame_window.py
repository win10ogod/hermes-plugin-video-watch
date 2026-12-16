"""Bound the image history on the wire, leaving stored conversation objects alone."""

IMAGE_TYPES = {"image", "input_image", "image_url", "output_image"}


def prune(request, max_recent_tool_images=12):
    if max_recent_tool_images <= 0:
        return request
    result = request
    for field in ("messages", "input"):
        entries = request.get(field)
        if not isinstance(entries, list):
            continue
        remaining = max_recent_tool_images
        updated = entries
        for index in reversed(range(len(entries))):
            entry = entries[index]
            if not isinstance(entry, dict):
                continue
            if entry.get("role") == "tool":
                key = "content"
            elif entry.get("type") in (
                "function_call_output",
                "computer_call_output",
                "custom_tool_call_output",
            ):
                key = "output"
            else:
                continue
            body = entry.get(key)
            envelope = isinstance(body, dict) and body.get("_multimodal")
            parts = body.get("content") if envelope else body
            single = isinstance(parts, dict)
            if single:
                parts = [parts]
            if not isinstance(parts, list):
                continue
            indices = [
                i
                for i, p in enumerate(parts)
                if isinstance(p, dict) and p.get("type") in IMAGE_TYPES | {"computer_screenshot"}
            ]
            expired = len(indices) - remaining
            remaining = max(0, -expired)
            if expired <= 0:
                continue
            removed = set(indices[:expired])
            kept = [p for i, p in enumerate(parts) if i not in removed]
            if not kept:
                kept = [
                    dict(
                        type="input_text" if field == "input" else "text",
                        text="[earlier tool image omitted]",
                    )
                ]
            replacement = dict(body, content=kept) if envelope else kept
            if single:
                replacement = "[earlier tool image omitted]"
            if updated is entries:
                updated = entries.copy()
            updated[index] = dict(entry, **{key: replacement})
        if updated is not entries:
            result = dict(result, **{field: updated})
    return result
