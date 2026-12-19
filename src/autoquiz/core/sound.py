# Sounds: soft sine waves with an envelope, synthesized in memory and played asynchronously (non-blocking).
try:
    import winsound
except ImportError:
    winsound = None  # type: ignore[assignment]

SFX = {
    "start": [(587, 40, 0.22), (880, 70, 0.22)],
    "ok": [(523, 90, 0.28), (659, 90, 0.28), (784, 90, 0.28), (1047, 260, 0.30)],
    "fail": [(440, 110, 0.28), (349, 130, 0.28), (262, 280, 0.28)],
    "stop": [(784, 60, 0.22), (587, 60, 0.22), (392, 140, 0.22)],
    "change": [(659, 60, 0.28), (988, 90, 0.30), (659, 60, 0.28), (988, 120, 0.30)],
}

_SFX_WAV: dict[str, bytes] = {}


def _make_wav(notes, rate=22050):
    import io
    import math
    import struct
    import wave

    total = sum(int(rate * ms / 1000) for _f, ms, _v in notes) + int(rate * 0.25)
    mix = [0.0] * total
    pos = 0
    for freq, ms, vol in notes:
        n = int(rate * ms / 1000)
        ring = n + int(rate * 0.18)
        for i in range(min(ring, total - pos)):
            att = min(1.0, i / max(1, int(rate * 0.004)))
            env = att * math.exp(-5.5 * i / ring)
            ph = 2 * math.pi * freq * i / rate
            v = math.sin(ph) + 0.35 * math.sin(2 * ph) + 0.12 * math.sin(3 * ph)
            mix[pos + i] += vol * env * v / 1.47
        pos += n
    frames = b"".join(struct.pack("<h", int(max(-32000, min(32000, 52000 * x)))) for x in mix)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def sfx(kind):
    if winsound is None:
        return
    try:
        if kind not in _SFX_WAV:
            _SFX_WAV[kind] = _make_wav(SFX[kind])
        winsound.PlaySound(_SFX_WAV[kind], winsound.SND_MEMORY | winsound.SND_ASYNC)
    except Exception:
        pass
