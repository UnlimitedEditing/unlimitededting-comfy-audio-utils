"""Plain-python tests for h3_sound_split (no ComfyUI, no torch). Run: python -I tests/test_h3_sound_split.py"""
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "h3_sound_split.py")
_s = importlib.util.spec_from_file_location("h3_sound_split", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)
split = m.split_prompt
BS = chr(92)  # a backslash, built so no editor or shell can eat it

# Jacob's hand-rolled trisulero-h3 prompt (2026-12-01), with Graydient's escaped dialogue tag
JACOB = ("integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames an old fisherman with "
         "weathered hands and a slow, raspy voice (S1) seated on a wooden dock at dusk, mending a fishing net across his lap. "
         "The camera pushes in with small amplitude at slow speed as he draws the twine tight, then looks up toward the lens "
         "and says: " + BS + "<d" + BS + ">[English] The tide is turning, lad.</d> He holds the gaze a beat, net still in his "
         "fingers, warm low sun glinting on the water behind him.\n\n"
         "overall_soundscape: Gulls cry overhead in short calls. Water laps steadily against the dock pilings. Twine scrapes "
         "softly through the net mesh and wood creaks under his shift.\n\n"
         "non_diegetic_music: A slow accordion waltz in three-four time, sparse left-hand chords and a gentle right-hand "
         "melody, moderate dynamics fading slightly at the end.")
SHOT = JACOB.split("\n\n")[0].replace(BS + "<d" + BS + ">", "<d>")
FOX = ("A red fox trots through a snowy pine forest at dawn, the camera tracking low beside it. Snow crunches underfoot, "
       "birds chirp in the distance and a soft wind moves through the branches.")
FISH = ('An old fisherman (S1) with a raspy voice mends a net on a wooden dock. He looks up and says "The tide is turning, '
        'lad." Gulls cry overhead and water laps against the pilings. A slow melancholic accordion waltz plays.')


def test_passthrough():
    assert split(JACOB, -1)["h3"] == JACOB
    assert split("", 1)["h3"] == ""


def test_structured_spec():
    r = split(JACOB, 1)
    parts = r["h3"].split("\n\n")
    assert parts[0] == SHOT  # shot text untouched (only the tag unescaped)
    assert parts[1] == "overall_soundscape: " + m.VOICE_ONLY
    assert parts[2] == "non_diegetic_music: silence" and len(parts) == 3
    assert r["fx"].startswith(m.FX_PREFIX) and "Gulls cry overhead in short calls." in r["fx"]
    assert "wood creaks under his shift" in r["fx"]
    assert "accordion waltz in three-four time" in r["music"] and r["music"].endswith("Instrumental.")
    assert r["has_music"]


def test_structured_mode0_keeps_sound_with_h3():
    r = split(JACOB, 0)
    assert "overall_soundscape: Gulls cry overhead" in r["h3"] and "non_diegetic_music: A slow accordion waltz" in r["h3"]
    assert r["fx"] == "" and r["music"] == "" and not r["has_music"]


def test_no_music_field_or_silence():
    r = split(JACOB.split("\n\nnon_diegetic_music:")[0] + "\n\nnon_diegetic_music: N/A", 1)
    assert not r["has_music"] and r["music"] == "" and r["h3"].endswith("non_diegetic_music: silence")
    r = split(JACOB.split("\n\noverall_soundscape:")[0], 1)  # no sound fields at all: room tone of the place
    assert "room tone" in r["fx"] and "wooden dock" in r["fx"] and "(S1)" not in r["fx"]


def test_prose_is_formatted_then_split():
    r = split(FOX, 1)
    assert r["h3"].startswith("integrated_multimodal_description: [Shot 1] Live-action, cinematic.")
    assert "crunch" not in r["h3"] and "chirp" not in r["h3"]
    assert "soft wind moves through the branches" in r["h3"]  # visual, stays in the picture
    assert "birds chirp" in r["fx"].lower() and "snow crunches" in r["fx"].lower() and not r["has_music"]
    r = split(FISH, 1)
    assert "<d>[English] The tide is turning, lad.</d>" in r["h3"]
    assert "Gulls" not in r["h3"] and "accordion" not in r["h3"]
    assert "gulls cry overhead" in r["fx"].lower() and "accordion waltz" in r["music"]


def test_prose_mode0_sorts_sound_into_fields():
    r = split(FISH, 0)
    assert "overall_soundscape: Gulls cry overhead, water laps against the pilings." in r["h3"]
    assert "non_diegetic_music: A slow melancholic accordion waltz plays." in r["h3"]


def test_tags_protected():
    p = "<Picture 1> walks into the bar <lora-h3:0.8> and slams the door; the glass shatters. She says " + BS + "<d" + BS + ">I hear music.</d>"
    r = split(p, 1)
    assert "slams the door" in r["h3"] and "the glass shatters" in r["h3"]
    assert "<Picture 1>" in r["h3"] and "<lora-h3:0.8>" in r["h3"] and "<d>I hear music.</d>" in r["h3"]
    assert "<" not in r["fx"] + r["music"] and not r["has_music"]


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            n += 1
    print(f"{n} tests ok")
