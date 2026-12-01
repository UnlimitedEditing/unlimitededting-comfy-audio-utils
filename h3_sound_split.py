"""UE_H3SoundSplit: a no-model prompt formatter + sound splitter for MiniMax H3 + a Stable Audio 3 sound bed.

Spec (Jacob, 2026-12-01): the H3 prompt is the trisulero-h3 skill's format (integrated_multimodal_description /
overall_soundscape / non_diegetic_music). H3 keeps the shot text exactly as written; its overall_soundscape is replaced
by a "clear recording of the speaker's voice only" sentence and non_diegetic_music by "silence", so H3 renders the voices
in their own acoustics. The original overall_soundscape text becomes the Stable Audio 3 sound-effects / room-tone /
ambience track, the original non_diegetic_music text the Stable Audio 3 music track. Mix with UE_DuckMix.

Plain prose (no fields) is formatted first, with plain rules (no LLM, instant): sound clauses (crunch, gulls cry, rain
patters...) move out of the shot text into overall_soundscape, music clauses into non_diegetic_music, "Live-action,
cinematic" opens the shot when no style is named, quoted speech after a speech verb becomes <d>[English] ...</d>.
Backslash-escaped d tags (Graydient's form) are unescaped. Dialogue, <Picture N>/<Subject N>/LoRA tags and "quoted on-screen text" are never split.

mode: -1 = raw pass-through, 0 = format only (the sound stays with H3, in its fields), 1 = voice-only H3 + SA3 tracks."""
import logging
import re

KEYS = ("integrated_multimodal_description", "detailed_description", "subject_definitions", "summary",
        "retention_analysis", "overall_soundscape", "non_diegetic_music")
SHOT_KEYS = ("integrated_multimodal_description", "detailed_description")
KEY_RE = re.compile(r"\b(" + "|".join(KEYS) + r")\s*:", re.I)

VOICE_ONLY = ("A clear recording of the speaker's voice, no ambience, room tone or other environmental sounds, only the "
              "direct feedback affecting their voice.")
MUSIC_OFF = "silence"
FX_PREFIX = "Realistic location sound recording of ambience, room tone and sound effects. "
GENERIC_SOUND = "Natural sound of the scene, matching the visible action."

# tokens: TOK for <tags> and "quoted text", DTOK for <d>dialogue</d> (a sentence may end right after a line of dialogue)
TOK_O, TOK_C, DTOK_O, DTOK_C = "⟦", "⟧", "⟪", "⟫"
ANYTOK = re.compile("[" + TOK_O + DTOK_O + r"](\d+)[" + TOK_C + DTOK_C + "]")


def _w(words):
    return re.compile(r"\b(?:" + words + r")\b", re.I)


# a clause with one of these is about SOUND
PURE_SOUND = _w(r"sounds?|hear|hears|heard|hearing|audible|noises?|noisy|echo(?:es|ing)?|reverb\w*|ambien(?:ce|t)|"
                r"soundscape|room tone|foley|hum|hums|humming|buzz(?:es|ing)?|whirr?(?:s|ing)?|crunch(?:es|ing)?|"
                r"crackl(?:e|es|ing)|chirp(?:s|ing)?|tweet(?:s|ing)?|birdsong|caw(?:s|ing)?|squawk(?:s|ing)?|"
                r"howl(?:s|ing)?|bark(?:s|ing)?|growl(?:s|ing)?|rumbl(?:e|es|ing)|thunder(?:s|ing|ous)?|"
                r"drip(?:s|ping)?|patter(?:s|ing)?|rustl(?:e|es|ing)|whistl(?:e|es|ing)|whoosh(?:es|ing)?|"
                r"swoosh(?:es|ing)?|clatter(?:s|ing)?|clang(?:s|ing)?|clink(?:s|ing)?|thud(?:s|ding)?|"
                r"thump(?:s|ing)?|creak(?:s|ing)?|squeak(?:s|ing)?|hiss(?:es|ing)?|sizzl(?:e|es|ing)|"
                r"click(?:s|ing)?|tick(?:s|ing)?|beep(?:s|ing)?|ringing|rings? out|sirens?|honk(?:s|ing)?|"
                r"chim(?:e|es|ing)|footsteps?|applause|chatter(?:s|ing)?|murmur(?:s|ing)?|babbl(?:e|es|ing)|din|"
                r"cacophony|wail(?:s|ing)?|laps|lapping|jingl(?:e|es|ing)|rattl(?:e|es|ing)|purr(?:s|ing)?|"
                r"croak(?:s|ing)?|drone of|pitter-patter")
# visible action that also makes a sound: stays in H3's picture text AND is copied to the bed
ACTION_SOUND = _w(r"crash(?:es|ing)?|splash(?:es|ing)?|bang(?:s|ing)?|slam(?:s|med|ming)?|boom(?:s|ing)?|"
                  r"roar(?:s|ing)?|explod(?:e|es|ing)|explosions?|shatter(?:s|ed|ing)?|knock(?:s|ing)?|"
                  r"clap(?:s|ping)?|stomp(?:s|ing)?|smash(?:es|ing)?|gunshots?|fires? a shot|pops?|popping")
# a sound word plus one of these = the source moves in the picture ("rumbles past", "clatters onto the counter")
MOTION = _w(r"past|by|through|across|along|toward|towards|away|into|onto|off of|down|over")
MUSIC = _w(r"music|musical|songs?|melod(?:y|ies|ic)|score|soundtrack|piano|guitars?|violins?|cellos?|strings|synths?|"
           r"synthesizers?|drums?|drumming|beat|orchestra\w*|jazz|rock music|techno|house music|lo-fi|hip-hop|bpm|"
           r"tempo|chords?|bass ?line|ballad|choir|anthem|instrumental|saxophone|trumpet|harp|flute|accordion|organ|"
           r"waltz|fingerpicking")
AMBIENT_SRC = _w(r"wind|winds|breeze|rain|rainfall|downpour|drizzle|storm|thunder|birds?|birdsong|gulls?|seagulls?|"
                 r"insects?|crickets?|cicadas?|frogs?|traffic|city|street noise|crowd|chatter|murmur\w*|waves?|ocean|"
                 r"sea|surf|river|stream|brook|creek|waterfall|water|leaves|forest|jungle|distant|distance|"
                 r"background|room tone|ambien(?:ce|t)|air conditioning|fridge|refrigerator|fan|engine hum|hum of|"
                 r"rumble of|fireplace|campfire|clock")
VOICE = _w(r"says?|said|speaks?|speaking|spoke|asks?|asked|repl(?:y|ies|ied)|shouts?|shouted|yells?|yelled|"
           r"whispers?|whispered|sings?|singing|sang|laughs?|laughing|laughter|screams?|screaming|cries|crying|sobs?|"
           r"sighs?|gasps?|breath(?:es|ing)?|mutters?|muttered|calls? out|voices?|dialogue|narrat\w*|exclaims?|"
           r"announces?|tells?|told|giggles?|chuckles?|groans?|grunts?")
# animal / crowd calls are ambience, not voices
CALL = _w(r"cry|cries|crying|calls?|calling|sings?|singing|sang|screech(?:es|ing)?|hoots?|hooting|coos?|cooing|"
          r"bleats?|moos?|neighs?|chants?|cheers?|cheering|chatter\w*|murmur\w*")
NONHUMAN = _w(r"birds?|gulls?|seagulls?|crows?|owls?|crowd|people in the background|insects?|crickets?|frogs?|"
              r"dogs?|wolf|wolves|cows?|sheep|horses?|wind|kettle|engine|machine|radio|television|tv|speaker|band|"
              r"choir|fans in the stands|spectators")
STYLE = _w(r"live-action|cinematic|photoreal\w*|realistic|documentary|footage|anime|cartoon\w*|animated|animation|"
           r"pixel|illustrat\w*|painting|painted|watercolou?r|claymation|stop-motion|cgi|3d render|cel-shaded|comic|"
           r"sketch|drawing|vhs|film grain|8mm|16mm|35mm")
CAMERA = _w(r"camera|shot|frame|framing|close-up|closeup|wide angle|zoom\w*|pans?|panning|tracking|dolly|crane|"
            r"handheld|lens|focus|angle")
SPEECH_QUOTE = re.compile(
    r"\b(say|says|said|ask|asks|asked|reply|replies|replied|shout|shouts|shouted|whisper|whispers|whispered|yell|"
    r"yells|yelled|mutter|mutters|muttered|exclaims?|exclaimed|announces?|announced|tells?|told|calls? out|called out|"
    r"adds?|added|continues|continued)\b([^\"“”.]{0,60}?)[\"“]([^\"“”]{1,300})[\"”]", re.I)
ALIGN = re.compile(r"^\s*(for the target video|how the reference pictures align)", re.I)
NA = re.compile(r"^\s*(n/?a|none|no music|nothing|silence|silent|-)?\s*\.?\s*$", re.I)
_DELIM = re.compile(r"(,\s+|;\s+|\s+and\s+|\s+while\s+|\s+—\s+|\s+-\s+)", re.I)


def _norm(text):
    return text.replace("\\<", "<").replace("\\>", ">").replace("\r\n", "\n").strip()


def _protect(text):
    """Swap dialogue, <tags> and "quoted text" for tokens so splitting never cuts them."""
    spans = []

    def keeper(o, c):
        def keep(m):
            spans.append(m.group(0))
            return f"{o}{len(spans) - 1}{c}"
        return keep
    t = re.sub(r"<d>.*?</d>", keeper(DTOK_O, DTOK_C), text, flags=re.S | re.I)
    t = re.sub(r"<[^<>\n]{1,80}>", keeper(TOK_O, TOK_C), t)
    t = re.sub(r"[\"“][^\"“”\n]{1,300}[\"”]", keeper(TOK_O, TOK_C), t)
    return t, spans


def _restore(text, spans):
    for _ in range(3):  # nested tokens (a tag inside dialogue) come back in turn
        text = ANYTOK.sub(lambda m: spans[int(m.group(1))], text)
    return text


def _plain(text):
    return ANYTOK.sub(" ", text)


def _quotes_to_dialogue(text):
    if re.search(r"<d>", text, re.I):
        return text

    def rep(m):
        words = m.group(3).strip()
        lang = "" if re.match(r"\s*\[", words) else ("[English] " if words.isascii() else "")
        return f"{m.group(1)}{m.group(2)}<d>{lang}{words}</d>"
    return SPEECH_QUOTE.sub(rep, text)


def classify(clause, all_sound=False):
    """visual | voice | ambient | foley | music | action (visible action that also sounds).
    all_sound: the clause comes from overall_soundscape, so it is a sound even without a sound word."""
    if DTOK_O in clause:
        return "voice"
    plain = _plain(clause)
    if CALL.search(plain) and NONHUMAN.search(plain):
        return "ambient"
    if VOICE.search(plain):
        return "voice"
    if MUSIC.search(plain) and not CAMERA.search(plain):
        return "music"
    if PURE_SOUND.search(plain):
        if MOTION.search(plain) and not all_sound:
            return "action"
        return "ambient" if AMBIENT_SRC.search(plain) else "foley"
    if ACTION_SOUND.search(plain):
        return "action"
    if all_sound:
        return "ambient" if AMBIENT_SRC.search(plain) else "foley"
    return "visual"


def _sentences(text):
    pat = r"(?<=[.!?])\s+|(?<=" + DTOK_C + r")\s+(?=[A-Z" + TOK_O + DTOK_O + "])"
    return [s for s in re.split(pat, text.strip()) if s.strip()]


def split_text(text, all_sound=False):
    """-> (kept_text, {ambient, foley, music, action, voice: [clauses]}, ambient_context_clauses)"""
    out = {"ambient": [], "foley": [], "music": [], "action": [], "voice": []}
    context, kept_sents = [], []
    for sent in _sentences(text):
        end = sent[-1] if sent[-1] in ".!?" else ""
        body = sent[:-1] if end else sent
        parts = _DELIM.split(body)
        pairs = list(zip([""] + parts[1::2], parts[0::2]))
        # a 1-2 word fragment with nothing to classify ("A slow", "A black") belongs to the next clause:
        # "A slow, melancholic accordion waltz plays" / "A black and white cat leaps"
        merged, carry = [], None
        for d, c in pairs:
            if carry is not None:
                d, c, carry = carry[0], carry[1] + d + c, None
            if len(c.split()) <= 2 and ANYTOK.search(c) is None and classify(c, all_sound) == "visual":
                carry = (d, c)
                continue
            merged.append((d, c))
        if carry is not None:
            merged.append(carry)
        keep, removed = [], False
        for d, c in merged:
            if not c.strip():
                continue
            cat = classify(c, all_sound)
            if cat in ("ambient", "foley", "music"):
                out[cat].append(c.strip())
                removed = True
                continue
            if cat in ("action", "voice"):
                out[cat].append(c.strip())
            if cat == "visual" and AMBIENT_SRC.search(_plain(c)) and not CAMERA.search(_plain(c)):
                context.append(c.strip())
            keep.append((d, c))
        if not removed:
            kept_sents.append(sent)
            continue
        if keep:
            s = "".join(d + c for d, c in keep).strip()
            s = re.sub(r"^(,|;|and|while|—|-)\s+", "", s, flags=re.I)
            kept_sents.append(s[:1].upper() + s[1:] + (end or ("" if s.endswith(DTOK_C) else ".")))
    return " ".join(kept_sents), out, context


def _sections(text):
    """Split a structured H3 prompt into [(key or None, body)], keeping the order."""
    ms = list(KEY_RE.finditer(text))
    if not ms:
        return None
    out = [(None, text[:ms[0].start()])] if text[:ms[0].start()].strip() else []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append((m.group(1).lower(), text[m.end():end].strip()))
    return out


def _lower_first(c):
    return c[:1].lower() + c[1:] if c[:1].isupper() and not c[1:2].isupper() else c


def _tags(clauses):
    seen, out = set(), []
    for c in clauses:
        c = c.strip().rstrip(".").strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(_lower_first(c))
    return ", ".join(out)


def _sentence(s):
    s = s.strip()
    return (s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?")) else ".")) if s else s


def _sa3_clean(text):
    """What SA3 should not read: speaker labels, voice descriptions, <Picture N> tags, dialogue."""
    t = re.sub(r"<d>.*?</d>", " ", text, flags=re.S | re.I)
    t = re.sub(r"(?:\s*\b(?:in|from|of|like)\b)?\s*<[^<>]{1,80}>", " ", t)
    t = re.sub(r"\(S\d+\)", " ", t)
    t = re.sub(r"\bwith an? [^,.;]*?\bvoice\b", " ", t, flags=re.I)
    t = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", t))
    return t.strip(" ,")


def _setting(shot_text):
    """First picture sentence without camera / style clauses (original wording kept): the place, for the room-tone layer."""
    for sent in _sentences(shot_text):
        body = sent.rstrip(".!?")
        parts = _DELIM.split(body)
        clauses, delims = parts[0::2], [""] + parts[1::2]
        keep = [(d, c) for d, c in zip(delims, clauses) if c.strip() and not CAMERA.search(_plain(c))
                and not STYLE.search(_plain(c)) and not re.fullmatch(r"\s*\[Shot \d+\]\s*", c)]
        if keep:
            s = "".join(d + c for d, c in keep).strip()
            return re.sub(r"^(\[Shot \d+\]\s*)?(,|;|and|while)?\s*", "", s, flags=re.I)
    return ""


def _field_text(body, spans):
    return _sa3_clean(_restore(body, spans)).strip()


def split_prompt(prompt, mode=1, add_style=True):
    """Pure function (tested without ComfyUI). -> dict(h3, fx, music, has_music, report).

    Jacob's spec (2026-12-01): the H3 prompt keeps its shot text exactly; overall_soundscape becomes VOICE_ONLY and
    non_diegetic_music becomes "silence". The original soundscape text is the SA3 sound-effects / room-tone / ambience
    track, the original music text the SA3 music track. Plain prose is first formatted into the three fields."""
    if mode < 0 or not prompt.strip():
        return {"h3": prompt, "fx": "", "music": "", "has_music": False, "report": "pass-through"}
    text = _quotes_to_dialogue(_norm(prompt))
    tok, spans = _protect(text)
    secs = _sections(tok)
    sound, music, context = "", "", []
    if secs is None:  # plain prose -> the three H3 fields; sound clauses move out of the shot text into the sound fields
        pre, sents = [], _sentences(tok)
        while sents and ALIGN.match(sents[0]):
            pre.append(sents.pop(0))
        shot, b, context = split_text(" ".join(sents))
        if add_style and not STYLE.search(_plain(shot)):
            shot = "Live-action, cinematic. " + shot
        secs = ([(None, " ".join(pre))] if pre else []) + [("integrated_multimodal_description", "[Shot 1] " + shot)]
        sound = _sentence(_tags(b["ambient"] + b["foley"] + b["action"]))
        music = _sentence(_tags(b["music"]))
    else:  # structured: shot text untouched, only the two sound fields are read and replaced
        kept = []
        for key, body in secs:
            if key == "overall_soundscape":
                sound = "" if NA.match(body) else body
            elif key == "non_diegetic_music":
                music = "" if NA.match(body) else body
            else:
                kept.append((key, body))
        secs = kept
    if mode == 0:  # bed off: the sound stays with H3, in its own fields
        secs += [("overall_soundscape", sound or GENERIC_SOUND), ("non_diegetic_music", music or "N/A")]
    else:
        secs += [("overall_soundscape", VOICE_ONLY), ("non_diegetic_music", MUSIC_OFF)]
    h3 = _restore("\n\n".join((f"{k}: {v}" if k else v).strip() for k, v in secs), spans)
    fx = _field_text(sound, spans)
    if not fx:  # nothing described: room tone of the place, from the first picture sentence
        shot_text = " ".join(v for k, v in secs if k in SHOT_KEYS)
        place = _sa3_clean(_restore(_setting(shot_text), spans)) or "a quiet room"
        amb = _sa3_clean(_restore(_tags(context), spans))
        fx = "Quiet room tone and natural background ambience of the location: " + place + (". " + amb if amb else "") + "."
    fx = FX_PREFIX + fx
    mu = _field_text(music, spans)
    if mu and not re.search(r"\binstrumental\b", mu, re.I):
        mu = mu.rstrip(". ") + ". Instrumental."
    report = f"mode {mode} | fx: {fx} | music: {mu or '-'}"
    return {"h3": h3, "fx": fx if mode >= 1 else "", "music": mu if mode >= 1 else "",
            "has_music": bool(mu) and mode >= 1, "report": report}


class H3SoundSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "mode": ("INT", {"default": 1, "min": -1, "max": 1,
                             "tooltip": "-1 raw prompt, 0 format only (sound stays with H3), 1 H3 voice only + SA3 fx and music"}),
            "add_style": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("h3_prompt", "fx_prompt", "music_prompt", "has_music", "report")
    FUNCTION = "run"
    CATEGORY = "audio/utils"

    def run(self, prompt, mode, add_style):
        # what the platform actually delivered (its prompt parser can strip [..] and <..> before this node runs)
        print(f"[UE_H3SoundSplit] input: {prompt!r}"[:2000])
        r = split_prompt(prompt, int(mode), bool(add_style))
        logging.info("[UE_H3SoundSplit] %s", r["report"])
        print(f"[UE_H3SoundSplit] {r['report']}\n[UE_H3SoundSplit] H3 prompt: {r['h3']}")
        # SA3 encoders never get an empty string: a placeholder keeps the (lazy, skipped) branches valid
        return (r["h3"], r["fx"] or "quiet room tone", r["music"] or "silence", r["has_music"], r["report"])


NODE_CLASS_MAPPINGS = {"UE_H3SoundSplit": H3SoundSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_H3SoundSplit": "Text - H3 prompt formatter + sound-bed split"}
