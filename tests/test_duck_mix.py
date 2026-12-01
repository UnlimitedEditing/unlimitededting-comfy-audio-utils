"""Tests for duck_mix (needs torch). Run: python -I tests/test_duck_mix.py"""
import importlib.util
import math
import os

import torch

_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "duck_mix.py")
_s = importlib.util.spec_from_file_location("duck_mix", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)
SR = m.SR
g = torch.Generator().manual_seed(0)


def tone(sec, hz, db, sr=SR, ch=2):
    t = torch.arange(int(sec * sr)) / sr
    x = math.sqrt(2) * 10 ** (db / 20) * torch.sin(2 * math.pi * hz * t)
    return x.repeat(ch, 1)


def noise(sec, db, sr=SR, ch=2):
    return torch.randn(ch, int(sec * sr), generator=g) * 10 ** (db / 20)


def A(w, sr=SR):
    return {"waveform": w[None], "sample_rate": sr}


def rms_db(w, t0, t1, sr=SR):
    seg = w[..., int(t0 * sr):int(t1 * sr)]
    return float(10 * torch.log10(seg.pow(2).mean() + 1e-12))


def speechlike(sec=5.0, on=(2.0, 3.0), db=-20.0, sr=SR):
    """Mono voice track: a 2-tone 'voice' between on[0] and on[1], near-silence elsewhere."""
    v = torch.zeros(1, int(sec * sr))
    a, b = int(on[0] * sr), int(on[1] * sr)
    t = torch.arange(b - a) / sr
    v[0, a:b] = 10 ** (db / 20) * (torch.sin(2 * math.pi * 220 * t) + torch.sin(2 * math.pi * 1100 * t))
    return v


def test_levels_and_length():
    v = speechlike()
    mix, bed, rep = m.duck_mix(A(v), A(noise(8.0, -30)), A(tone(8.0, 440, -15)), duck_db=0)
    assert mix["sample_rate"] == SR and mix["waveform"].shape == (1, 2, v.shape[-1]), mix["waveform"].shape
    speech = rms_db(v, 2.0, 3.0)
    b = bed["waveform"][0]
    # fx + music: each set relative to the speech level; together about speech - 8 (+) speech - 10 = speech - 5.9
    want = 10 * math.log10(10 ** ((speech - 8) / 10) + 10 ** ((speech - 10) / 10))
    got = rms_db(b, 0.5, 1.5)
    assert abs(got - want) < 1.5, (got, want, rep)


def test_duck_starts_before_the_voice_and_recovers():
    v = speechlike()
    _, bed, rep = m.duck_mix(A(v), A(noise(5.0, -30)), None, duck_db=12, lookahead_ms=150, release_ms=250)
    b = bed["waveform"][0]
    base = rms_db(b, 0.8, 1.6)
    assert rms_db(b, 1.70, 1.80) > base - 1.0, "dip started too early"     # > 150 ms before: untouched
    assert rms_db(b, 1.90, 2.00) < base - 2.0, "no pre-emptive dip"       # inside the 150 ms look-ahead
    assert rms_db(b, 2.3, 2.7) < base - 6.0, "not ducked under the voice"  # full dip (mid 1.0, noise is broadband)
    assert abs(rms_db(b, 3.6, 4.4) - base) < 1.0, "did not recover"       # > 250 ms after the line


def test_background_residue_in_voice_is_not_speech():
    """H3's 'voice only' track kept steady sound ~10 dB under the line (v2 test): it must not set the speech level or duck."""
    v = speechlike() + noise(5.0, -32, ch=1)
    _, bed, rep = m.duck_mix(A(v), A(noise(5.0, -30)), None, duck_db=12)
    b = bed["waveform"][0]
    base = rms_db(b, 0.8, 1.6)
    assert rms_db(b, 3.6, 4.4) - base < 1.5 and abs(rms_db(b, 0.3, 0.8) - base) < 1.5, rep  # no dip on the residue
    assert rms_db(b, 2.3, 2.7) < base - 6.0, rep                                            # still ducks the line
    speech = float(rep.split("speech ")[1].split(" ")[0])
    assert speech > rms_db(v, 2.0, 3.0) - 2.0, rep                                         # level = the line, not the mean


def test_mono_32k_voice_and_missing_tracks():
    v32 = speechlike(sr=32000)
    mix, bed, rep = m.duck_mix(A(v32, 32000))
    assert mix["sample_rate"] == SR and float(bed["waveform"].abs().max()) == 0.0
    n = int(round(v32.shape[-1] * SR / 32000))
    assert abs(mix["waveform"].shape[-1] - n) <= 1


def test_no_speech_uses_reference_level():
    v = torch.zeros(1, SR * 3)
    _, bed, rep = m.duck_mix(A(v), A(noise(3.0, -40)), None)
    assert "none" in rep and abs(rms_db(bed["waveform"][0], 0.5, 2.5) - (m.REF_SPEECH_DB - 8)) < 1.5, rep


def test_level_controls():
    """voice gain moves only the voice; fx/music_below move each track against the voice (the user's three slots)."""
    v = speechlike()
    fx, mu = A(noise(5.0, -30)), A(tone(5.0, 440, -15))
    base_mix, base_bed, _ = m.duck_mix(A(v), fx, mu, duck_db=0)
    mix_v, bed_v, rep = m.duck_mix(A(v), fx, mu, duck_db=0, voice_gain_db=-6)
    assert torch.allclose(bed_v["waveform"], base_bed["waveform"]) and "voice -6.0 dB" in rep
    vo_v = mix_v["waveform"][0] - bed_v["waveform"][0]
    vo_0 = base_mix["waveform"][0] - base_bed["waveform"][0]
    assert abs((rms_db(vo_v, 2.2, 2.8) - rms_db(vo_0, 2.2, 2.8)) + 6) < 0.2
    _, bed_q, _ = m.duck_mix(A(v), fx, None, duck_db=0, fx_below_voice_db=14)
    _, bed_l, _ = m.duck_mix(A(v), fx, None, duck_db=0, fx_below_voice_db=8)
    assert abs((rms_db(bed_l["waveform"][0], 0.5, 1.5) - rms_db(bed_q["waveform"][0], 0.5, 1.5)) - 6) < 0.5


def test_no_clipping():
    v = speechlike(db=-3)
    mix, _, rep = m.duck_mix(A(v), A(noise(5.0, -3)), A(tone(5.0, 440, -3)), fx_below_voice_db=-20, music_below_voice_db=-20)
    assert float(mix["waveform"].abs().max()) <= 0.9801 and "scaled" in rep


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
    print(f"{n} tests ok")
