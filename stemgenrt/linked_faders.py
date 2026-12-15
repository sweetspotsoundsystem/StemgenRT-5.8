"""Sample-synchronous DJ controls for the release and a parallel adaptive estimate.

The gain axis is Drums, Bass, Vocals, Other. A gain trajectory can be split
anywhere. Compute the source signals continuously and apply the controls
after the separator, using the matching aligned dry block. These controls
produce one mix. They do not create four stable replacement stems.
"""
import torch

CONTROL = ("full", "narrow", "gap")
RATE = 44100
SAMPLES = 65536
MOVES = ("sweep", "kill", "stagger", "cross", "drums", "bass", "vocals", "other", "common", "three", "overlap")


def _check(x, shape):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype not in (torch.float32, torch.float64)
            or x.numel() == 0 or not torch.isfinite(x).all()):
        raise ValueError("Expected a finite physical block of the specified size")


def controls(gains):
    """Return the narrow weight and signed gap for unit linear gain arrays."""
    if not isinstance(gains, torch.Tensor) or gains.ndim != 3:
        raise ValueError("Expected a batch of four gain curves")
    _check(gains, (len(gains), 4, gains.size(-1)))
    if torch.any((gains < 0) | (gains > 1)):
        raise ValueError("Expected gains in [0, 1]")
    drums, bass, vocals, other = gains.unbind(1)
    a, b = drums - other, bass - other
    radius, spread = (a + b) * .5, (a - b) * .5
    # Only divide inside the active cone. Form the ratios before squaring.
    active = (4 * torch.maximum(spread.abs(), (vocals - other).abs()) < radius.abs())
    denom = torch.where(active, radius, 1.)
    alpha = (1 - 16 * ((spread / denom).square() + ((vocals - other) / denom).square())).relu().square()
    gap = ((torch.minimum(drums, bass) - torch.maximum(vocals, other)).relu()
           - (torch.minimum(vocals, other) - torch.maximum(drums, bass)).relu())
    return torch.where(active, alpha, 0.), gap


def direct(dry, stems, gains):
    """A common gain goes through dry. Only contrasts require separated audio."""
    base = gains[:, 3:4] * dry
    d, b, v = (gains[:, :3] - gains[:, 3:4]).unbind(1)
    rhythm = d[:, None] * stems[0] + b[:, None] * stems[1]
    return base + (rhythm + v[:, None] * stems[2])


def mixes(dry, release, filtered, gains):
    """Compare the release, the full filter and both controlled remixes.

    The inputs are one [2, samples] stereo block, two [3, 2, samples]
    estimates and a [settings, 4, samples] gain array. Values are linear.
    Each result is [settings, 2, samples]. The validation checks synchronize
    the device, so this reference is unsuitable for a hardware callback.
    """
    alpha, gap = controls(gains)
    size = gains.size(-1)
    for x, shape in ((dry, (2, size)), (release, (3, 2, size)), (filtered, (3, 2, size))):
        _check(x, shape)
        if x.dtype != gains.dtype or x.device != gains.device:
            raise ValueError("Expected matching device and precision")
    original = direct(dry, release, gains)
    full = direct(dry, filtered, gains)
    blended = torch.lerp(original, full, alpha[:, None])
    correction = (filtered[0] + filtered[1]) - (release[0] + release[1])
    grouped = original + gap[:, None] * correction
    return dict(release=original, full=full, narrow=blended, gap=grouped)


def gestures(*, device, dtype=torch.float32):
    """Fixed ramps with sample offsets, independent of passage and model."""
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected single or double precision")
    t = torch.arange(SAMPLES, device=device, dtype=dtype)
    unit = torch.ones_like(t)

    def ramp(left, right):
        return ((t - left) / (right - left)).clamp(0, 1)

    def dip(start, end, attack, release):
        return (1. - ramp(start, start + attack)) + ramp(end, end + release)

    sweep = dip(2048, 37376, 23808, 23808)
    kill = dip(8191, 48883, 220, 2205)
    d = dip(1024, 33280, 8960, 21760)
    b = dip(11776, 47872, 16448, 14208)
    cross = ramp(4097, 61439)
    # The same one-fader movement is used on all four individual controls.
    rows = [(sweep, sweep, unit, unit), (kill, kill, unit, unit),
            (d, b, unit, unit), (cross, cross, 1 - cross, 1 - cross)]
    rows.extend(tuple(sweep if k == j else unit for k in range(4)) for j in range(4))
    rows.append((sweep,) * 4)
    # Additional mixed controls probe the edges and the outside of both rules.
    vocal = dip(20480, 40960, 16384, 16384)
    rows.extend([(sweep, .875 * sweep + .125, .25 * vocal + .75, unit),
                 (1 - d, 1 - b, vocal, cross)])
    return torch.stack([torch.stack(row) for row in rows])
