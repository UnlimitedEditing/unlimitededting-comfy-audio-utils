"""Plain-python tests for h3_sound_split (no ComfyUI, no torch). Run: python -I tests/test_h3_sound_split.py"""
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "h3_sound_split.py")
_s = importlib.util.spec_from_file_location("h3_sound_split", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)
split = m.split_prompt

FOX = ("A red fox trots through a snowy pine forest at dawn, the camera tracking low beside it. Snow crunches underfoot, "
       "birds chirp in the distance and a soft wind moves through the branches.")
FISH = ('An old fisherman (S1) with a raspy voice mends a net on a wooden dock. He looks up and says "The tide is turning, '
        'lad." Gulls cry overhead and water laps against the pilings. A slow melancholic accordion waltz plays.')
BAKERY = ("integrated_multimodal_description: [Shot 1] Live-action, cinematic, medium shot of a baker kneading dough. "
          "The baker (S1) says \\<d\\>[English] Fresh bread, every morning.</d> A tray clatters onto the counter.\n\n"
          "overall_soundscape: Busy bakery ambience, an oven fan hums, distant street traffic.\n\n"
          "non_diegetic_music: Light acoustic guitar, 90 BPM, gentle fingerpicking.")


def test_passthrough():
    assert split(FOX, -1)["h3"] == FOX
    assert split("", 1)["h3"] == ""


def test_prose_voice_only():
    r = split(FOX, 1)
    assert r["h3"].startswith("integrated_multimodal_description: [Shot 1] Live-action, cinematic.")
    assert "crunch" not in r["h3"] and "chirp" not in r["h3"]
    assert "soft wind moves through the branches" in r["h3"]  # visual, stays in the picture
    assert "birds chirp" in r["ambience"] and "snow crunches" in r["foley"]
    assert r["has_foley"] and not r["has_music"]
    assert "non_diegetic_music: N/A" in r["h3"] and "Only the spoken voices" in r["h3"]


def test_quotes_become_dialogue_and_calls_are_ambience():
    r = split(FISH, 1)
    assert "<d>[English] The tide is turning, lad.</d>" in r["h3"]
    assert "Gulls" not in r["h3"] and "accordion" not in r["h3"]
    assert "gulls cry overhead" in r["ambience"] and "water laps" in r["ambience"]
    assert r["has_music"] and "accordion waltz" in r["music"]
    assert "(S1)" not in r["ambience"] and "voice" not in r["ambience"]


def test_structured_prompt():
    r = split(BAKERY, 1)
    assert "\\<" not in r["h3"] and "<d>[English] Fresh bread, every morning.</d>" in r["h3"]
    assert "oven fan" not in r["h3"] and "guitar" not in r["h3"]
    assert r["h3"].count("overall_soundscape:") == 1 and r["h3"].count("non_diegetic_music:") == 1
    assert "A tray clatters onto the counter." in r["h3"]  # visible action keeps its place in the picture
    assert "oven fan hums" in r["ambience"] and "distant street traffic" in r["ambience"]
    assert "guitar" in r["music"] and "tray clatters" in r["foley"]


def test_action_kept_and_tags_protected():
    p = "<Picture 1> walks into the bar <lora-h3:0.8> and slams the door; the glass shatters. She says \\<d\\>I hear music.</d>"
    r = split(p, 1)
    assert "slams the door" in r["h3"] and "the glass shatters" in r["h3"]
    assert "<Picture 1>" in r["h3"] and "<lora-h3:0.8>" in r["h3"] and "<d>I hear music.</d>" in r["h3"]
    assert "<" not in r["ambience"] + r["foley"] + r["music"]
    assert not r["has_music"]  # "music" inside dialogue is a line, not a music cue


def test_mode2_keeps_foley_with_h3():
    r = split(FOX, 2)
    assert "snow crunches underfoot" in r["h3"] and not r["has_foley"] and r["foley"] == ""
    assert "birds chirp" in r["ambience"]


def test_mode0_formats_only():
    r = split(FISH, 0)
    assert "overall_soundscape: Gulls cry overhead, water laps against the pilings." in r["h3"]
    assert "non_diegetic_music: A slow melancholic accordion waltz plays." in r["h3"]


def test_style_not_added_when_named():
    r = split("Anime style, a girl runs across a rooftop at sunset while a train rumbles past below.", 1)
    assert "Live-action" not in r["h3"] and "train rumbles past below" in r["h3"]
    assert "train rumbles past" in r["foley"]


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            n += 1
    print(f"{n} tests ok")
