"""UE_ModeGuard: pass a STRING through, or stop the job with a clear message when a check fails.

Why (2026-12-01, trisulero-all): when a mode's input does not arrive (a video for extend / character replace, a picture
for references), the graph quietly falls back to another mode and renders a valid but WRONG clip (a skill-written
`/initvideo:<url>` stayed in the prompt text, nothing was swapped, nobody could tell why). With `/slot1` as a mode LOCK,
the workflow computes `ok` from what arrived and this node raises instead. Put it on the prompt path (prompt -> guard ->
everything that encodes it) so it runs before any model loads."""


class ModeGuard:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": ""}),
            "ok": ("BOOLEAN", {"default": True}),
            "message": ("STRING", {"multiline": True, "default": "A required input did not arrive."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "utils"

    def run(self, text, ok, message):
        if not ok:
            print(f"[UE_ModeGuard] STOPPED: {message}")
            raise RuntimeError(f"[UE_ModeGuard] {message}")
        return (text,)


NODE_CLASS_MAPPINGS = {"UE_ModeGuard": ModeGuard}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_ModeGuard": "Utils - Mode guard (stop when a locked mode's input is missing)"}
