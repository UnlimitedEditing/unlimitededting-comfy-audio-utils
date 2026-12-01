"""UE_DuckMix: lay a sound-effects / ambience track and a music track under a voice track, levelled against the voice and
ducked out of its way with a 3-band look-ahead sidechain.

Spec (Jacob, 2026-12-01, trisulero-foley): room tone / ambience about 8 dB under the voice, music about 10 dB under it;
both dip when someone speaks, starting ~150 ms BEFORE the voice peak (a pre-emptive crossfade), in the bass, mid and high
bands, and come back after the line.

How:
1. Everything is brought to 44.1 kHz stereo and cut / padded to the voice's length (the video's length).
2. Levels: the speech level is the mean power of the voice's LOUD 23 ms frames (within 6 dB of its 95th percentile), so
   leftover background in H3's track does not count as speech; each bed track's level is measured the same way (its loud
   frames: SA3 pieces are loud at the start and quiet later, so a mean let the opening sit only 0-4 dB under the speech in
   the v3 test). A track's gain puts it `*_below_voice_db` under the speech. No speech: the reference is -20 dBFS.
3. Duck: per 10 ms frame, voice activity = how close the voice's 150-5000 Hz band power is to its speech level (full at
   4 dB under, none at 12 dB under). A linear ramp reaches full depth `lookahead_ms` ahead of each active frame and lets
   go over `release_ms` after it. The dip is `duck_db` deep, scaled per band in the STFT domain: bass (< 200 Hz)
   x bass_depth, mid (300-3500 Hz, the voice) x mid_depth, high (> 5000 Hz) x high_depth, crossfaded in between.
4. 20 ms fade-in and `fade_out_ms` fade-out on the bed, `voice_gain_db` on the voice, sum, and scale the mix down if it
   would clip. The three levels (voice gain, fx and music under the voice) are the user's mix controls.
Pure torch, CPU, a few hundred ms for 10 s of audio. Outputs the mix, the bed alone (for listening) and a level report."""
import math

import torch
import torch.nn.functional as F

SR = 44100
N_FFT, HOP, WIN = 2048, 441, 1024  # 10 ms frames
REF_SPEECH_DB = -20.0


def _resample(w, sr_in, sr_out):
    if sr_in == sr_out:
        return w
    try:
        import torchaudio
        return torchaudio.functional.resample(w, int(sr_in), int(sr_out))
    except Exception:  # no torchaudio: linear interpolation (fine for a bed, not hi-fi)
        n = int(round(w.shape[-1] * sr_out / sr_in))
        return F.interpolate(w[None], size=n, mode="linear", align_corners=False)[0]


def _prep(audio, n=None):
    """AUDIO dict -> [2, T] float32 at 44.1 kHz (cut / zero-padded to n samples when n is given)."""
    if audio is None:
        return None
    w = audio["waveform"]
    w = (w[0] if w.dim() == 3 else w).detach().float().cpu()
    if w.dim() == 1:
        w = w[None]
    w = _resample(w, audio["sample_rate"], SR)
    w = w.repeat(2, 1) if w.shape[0] == 1 else w[:2]
    if n is not None:
        w = w[..., :n] if w.shape[-1] >= n else F.pad(w, (0, n - w.shape[-1]))
    return w


def _frame_db(w):
    """Power in dB (mean over channels, so uncorrelated stereo is not read 3 dB low) of 23 ms windows every 10 ms."""
    x = F.pad(w if w.dim() == 2 else w[None], (WIN // 2, WIN // 2))
    fr = x.unfold(-1, WIN, HOP)  # [C, frames, WIN]
    return 10 * torch.log10(fr.pow(2).mean(-1).mean(0) + 1e-12)


def _active_level(db, floor=-55.0, span=30.0):
    """Mean power (dB) over the frames within `span` dB of the loudest and above `floor`; None when nothing is active."""
    if db.numel() == 0:
        return None
    act = (db > db.max() - span) & (db > floor)
    if act.sum() < 3:
        return None
    return float(10 * torch.log10((10 ** (db[act] / 10)).mean()))


def _speech_level(db, floor=-55.0, top=6.0):
    """Level (dB) of the voice's LOUD frames: within `top` dB of the 95th percentile. H3's "voice only" track still carries
    some steady non-speech sound (v2 test: -28..-38 dBFS before a -19..-22 line); a mean over all active frames read that as
    speech and ducked 81% of the clip. None when there is (almost) nothing above the floor."""
    act = db > floor
    if act.sum() < 3:
        return None
    p95 = float(torch.quantile(db[act], 0.95))
    sel = act & (db > p95 - top)
    return float(10 * torch.log10((10 ** (db[sel] / 10)).mean()))


def _stft(w):
    return torch.stft(w, N_FFT, HOP, N_FFT, torch.hann_window(N_FFT), center=True, return_complex=True)


def _band_depth(bass, mid, high):
    f = torch.linspace(0, SR / 2, N_FFT // 2 + 1)
    pts = [(0, bass), (200, bass), (300, mid), (3500, mid), (5000, high), (SR / 2, high)]
    d = torch.empty_like(f)
    for (f0, v0), (f1, v1) in zip(pts[:-1], pts[1:]):
        m = (f >= f0) & (f <= f1)
        d[m] = v0 + (v1 - v0) * (f[m] - f0) / max(f1 - f0, 1e-9)
    return d


def _duck_curve(voice, speech_db, lookahead_ms, release_ms):
    """0..1 per STFT frame: 1 = full dip. Linear pre-ramp before each active frame, linear release after it."""
    spec = _stft(voice.mean(0, keepdim=True))[0]
    f = torch.linspace(0, SR / 2, spec.shape[0])
    band = (f >= 150) & (f <= 5000)
    p = spec[band].abs().pow(2).sum(0) / (N_FFT * N_FFT / 4)
    vb = 10 * torch.log10(p + 1e-12)
    ref = _speech_level(vb)
    if ref is None or speech_db is None:
        return torch.zeros(spec.shape[1])
    a = ((vb - (ref - 12.0)) / 8.0).clamp(0, 1)  # full dip within 4 dB of the speech level, none 12 dB under it
    L = max(1, int(round(lookahead_ms / 10.0)))
    R = max(1, int(round(release_ms / 10.0)))
    wl = 1 - torch.arange(L + 1) / (L + 1)  # weight of a frame k steps ahead
    pre = (F.pad(a, (0, L)).unfold(0, L + 1, 1) * wl).max(-1).values
    wr = (1 - torch.arange(R + 1) / (R + 1)).flip(0)  # weight of a frame k steps back
    post = (F.pad(a, (R, 0)).unfold(0, R + 1, 1) * wr).max(-1).values
    return torch.maximum(pre, post)


def duck_mix(voice, fx=None, music=None, fx_below_voice_db=8.0, music_below_voice_db=10.0, duck_db=6.0,
             lookahead_ms=150.0, release_ms=250.0, bass_depth=0.6, mid_depth=1.0, high_depth=0.8, fade_out_ms=300.0,
             voice_gain_db=0.0):
    """Pure function on AUDIO dicts. -> (mix AUDIO, bed AUDIO, report str)."""
    v = _prep(voice)
    n = v.shape[-1]
    speech_db = _speech_level(_frame_db(v))
    ref = speech_db if speech_db is not None else REF_SPEECH_DB
    curve = _duck_curve(v, speech_db, lookahead_ms, release_ms)
    depth = _band_depth(bass_depth, mid_depth, high_depth)
    gain_ft = 10 ** (-duck_db * depth[:, None] * curve[None, :] / 20)  # [F, frames]
    bed = torch.zeros_like(v)
    rep = [f"speech {('%.1f' % speech_db) if speech_db is not None else 'none (ref -20)'} dBFS",
           f"ducked {100 * float((curve > 0.5).float().mean()):.0f}% of frames"]
    for name, track, below in (("fx", fx, fx_below_voice_db), ("music", music, music_below_voice_db)):
        w = _prep(track, n)
        if w is None:
            continue
        lvl = _speech_level(_frame_db(w))
        if lvl is None:
            rep.append(f"{name} silent")
            continue
        g = max(-40.0, min(24.0, (ref - below) - lvl))
        S = _stft(w * 10 ** (g / 20))
        k = min(S.shape[-1], gain_ft.shape[-1])
        S[..., :k] = S[..., :k] * gain_ft[:, :k]
        bed += torch.istft(S, N_FFT, HOP, N_FFT, torch.hann_window(N_FFT), center=True, length=n)
        rep.append(f"{name} {lvl:.1f} dBFS {g:+.1f} dB -> {ref - below:.1f}")
    fi, fo = min(n, int(0.02 * SR)), min(n, int(fade_out_ms / 1000 * SR))
    if fi:
        bed[..., :fi] *= torch.linspace(0, 1, fi)
    if fo:
        bed[..., n - fo:] *= torch.linspace(1, 0, fo)
    if voice_gain_db:  # after the measuring, so the bed keeps its place against the voice as generated
        rep.append(f"voice {voice_gain_db:+.1f} dB")
    mix = v * 10 ** (voice_gain_db / 20) + bed
    peak = float(mix.abs().max()) if n else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
        rep.append(f"mix scaled {20 * math.log10(0.98 / peak):+.1f} dB to avoid clipping")
    return {"waveform": mix[None], "sample_rate": SR}, {"waveform": bed[None], "sample_rate": SR}, " | ".join(rep)


class DuckMix:
    @classmethod
    def INPUT_TYPES(cls):
        F_ = lambda d, lo, hi, st, tip: ("FLOAT", {"default": d, "min": lo, "max": hi, "step": st, "tooltip": tip})
        return {"required": {
            "voice": ("AUDIO",),
            "fx_below_voice_db": F_(8.0, -24.0, 60.0, 0.5, "sound effects / ambience level under the speech level"),
            "music_below_voice_db": F_(10.0, -24.0, 60.0, 0.5, "music level under the speech level"),
            "duck_db": F_(6.0, 0.0, 40.0, 0.5, "extra dip while someone speaks (0 = no ducking)"),
            "lookahead_ms": F_(150.0, 0.0, 1000.0, 10.0, "the dip starts this long before the voice"),
            "release_ms": F_(250.0, 10.0, 3000.0, 10.0, "the bed comes back over this long after the voice"),
            "bass_depth": F_(0.6, 0.0, 1.0, 0.05, "share of the dip below 200 Hz"),
            "mid_depth": F_(1.0, 0.0, 1.0, 0.05, "share of the dip at 300-3500 Hz (the voice)"),
            "high_depth": F_(0.8, 0.0, 1.0, 0.05, "share of the dip above 5 kHz"),
            "fade_out_ms": F_(300.0, 0.0, 5000.0, 10.0, "bed fade-out at the end"),
        }, "optional": {"fx": ("AUDIO",), "music": ("AUDIO",),
                        "voice_gain_db": F_(0.0, -40.0, 24.0, 0.5, "voice level change in the mix (the bed is placed before it)")}}

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("mix", "bed", "report")
    FUNCTION = "run"
    CATEGORY = "audio/utils"

    def run(self, voice, fx_below_voice_db, music_below_voice_db, duck_db, lookahead_ms, release_ms, bass_depth,
            mid_depth, high_depth, fade_out_ms, fx=None, music=None, voice_gain_db=0.0):
        mix, bed, rep = duck_mix(voice, fx, music, fx_below_voice_db, music_below_voice_db, duck_db, lookahead_ms,
                                 release_ms, bass_depth, mid_depth, high_depth, fade_out_ms, voice_gain_db)
        print(f"[UE_DuckMix] {rep}")
        return (mix, bed, rep)


NODE_CLASS_MAPPINGS = {"UE_DuckMix": DuckMix}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_DuckMix": "Audio - Duck Mix (bed under voice, 3-band look-ahead)"}
