"""Test a separator using a quiet stereo backing with opposite polarities.

Only the fixed synthetic percussion pair is used by the candidate. Replay
the pair alone to remove its even-order response, including any recurrent
startup behaviour. In a separator affine in waveform this change is zero
up to arithmetic roundoff. The diagnostic reference stems are optional
controls and never enter the candidate.
"""
from functools import lru_cache
import numpy as np

from .rate_shift_ensemble import checked_mix, checked_render

RATE = 44100
WIDTH = 153600
LEVEL = .01
PEAK = .1
SEED = 20261214
GAIN_LIMIT = 4.
KINDS = ("beat","diffuse","reference")
SIGNS = ("plus","minus")
PAIRS = tuple(k+"_"+s for k in KINDS for s in SIGNS)
ALONE = ("zero",*PAIRS)
MIXED = ("original","gain",*PAIRS)
SYSTEMS = ("original","half","full","uncentred","diffuse","reference","gain")
PRIMARY = "half"


def _stereo(x):
    if checked_mix(x).shape!=(2,WIDTH):
        raise ValueError("The experiment uses complete stereo excerpts")
    return x


def _level(x):
    data = x.astype(np.float64)
    peak = float(np.max(np.abs(data)))
    if not np.isfinite(peak):
        raise ValueError("Invalid backing")
    if not peak:
        return np.zeros_like(data,dtype=np.float32)
    factor = min(PEAK/peak, LEVEL/np.sqrt(np.mean(data*data)))
    return (data*factor).astype(np.float32)


@lru_cache(maxsize=1)
def synthetic():
    """A fixed 120 BPM pattern and a phase-scrambled stereo control.

    Apply the same random phase at each frequency in both channels. The
    power spectra and the cross-spectrum are retained to float precision.
    """
    rng = np.random.default_rng(SEED)
    data = np.zeros((2,WIDTH),np.float64)
    for tick, start in enumerate(range(0,WIDTH,RATE//4)):
        clap = tick%4==2
        n = min(WIDTH-start, 6800 if clap else 3300)
        t = np.arange(n)/RATE
        noise = np.diff(rng.standard_normal((2,n+1)))
        if clap:
            # Three short noise bursts in each clap.
            env = sum(np.where(t>=at,np.exp(-(t-at)/.018),0.) for at in (0.,.008,.017))
        else:
            env = (.65 if tick%2 else .9)*np.exp(-t/.013)
        data[:,start:start+n] = (noise + .4*noise[::-1])*env
    # Limit the crest factor before filtering, keeping the beat under 0.1 peak.
    freq = np.fft.rfft(np.tanh(.6*data))
    freq[:,np.fft.rfftfreq(WIDTH,1./RATE)<500.] = 0.
    phase = np.exp(2j*np.pi*rng.random(freq.shape[-1]))
    phase[[0,-1]] = 1.
    beat, diffuse = (_level(np.fft.irfft(z,n=WIDTH)) for z in (freq,freq*phase))
    for y in (beat,diffuse):
        if not np.isclose(np.sqrt(np.mean(y.astype(np.float64)**2)),LEVEL,rtol=1.e-6,atol=0.):
            raise ArithmeticError("The fixed level clipped")
        y.flags.writeable=False
    return beat,diffuse


def backgrounds(drums,vocals):
    beat,diffuse = synthetic()
    reference = _level(_stereo(drums).astype(np.float64)+_stereo(vocals))
    result = {"zero":np.zeros_like(beat)}
    for k,c in zip(KINDS,(beat,diffuse,reference),strict=True):
        result[k+"_plus"] = c.copy()
        result[k+"_minus"] = -c
    return result


def _checked_pair(data):
    if tuple(data)!=ALONE or np.any(_stereo(data["zero"])):
        raise ValueError("Missing silence or backing")
    for k in KINDS:
        a,b = (_stereo(data[k+"_"+s]) for s in SIGNS)
        if np.max(np.abs(a))>np.float32(PEAK) or not np.array_equal(a,-b):
            raise ValueError("Unmatched backing signals")
    if any(v.tobytes()!=data[k+"_plus"].tobytes()
           for k,v in zip(KINDS[:2],synthetic(),strict=True)):
        raise ValueError("Changed synthetic control")


def mixtures(wave,back):
    _checked_pair(back)
    x = _stereo(wave)
    power = np.square(x.astype(np.float64)).sum()
    cue = np.square(back["beat_plus"].astype(np.float64)).sum()
    gain = float(min(GAIN_LIMIT,np.sqrt(1.+cue/power))) if power else 1.
    return dict(original=x, gain=(x.astype(np.float64)*gain).astype(np.float32),
                **{k:x+back[k] for k in PAIRS}),gain


def render_set(trials,render_many):
    """Use independent separator states. A batch has at most four streams."""
    if tuple(trials) not in (MIXED,ALONE):
        raise ValueError("Incorrect call schedule")
    rows = list(trials.items())
    result = {}
    for start in range(0,len(rows),4):
        batch = rows[start:start+4]
        waves = [_stereo(x) for _,x in batch]
        signatures = [x.tobytes() for x in waves]
        outputs = render_many(waves)
        for (key,x),identity,y in zip(batch,signatures,outputs,strict=True):
            if identity!=x.tobytes():
                raise ValueError("A renderer changed the input")
            result[key] = checked_render(x,lambda _,v=y:v)
    return result


def _emit(dry,original,bass):
    out = original.copy()
    out[1] = bass
    out[3] = dry-((out[0]+out[1])+out[2])
    return checked_render(dry,lambda _:out)


def response(mixed,alone,key):
    """Return the centred even response and the odd interaction, in float64."""
    if key not in KINDS:
        raise ValueError("Unknown backing")
    a,b = (key+"_"+s for s in SIGNS)
    def difference(k):
        return mixed[k][1].astype(np.float64)-alone[k][1]
    plus,minus = difference(a),difference(b)
    return .5*(plus+minus)+alone["zero"][1], .5*(plus-minus)


def half_step(dry,mixed,alone):
    """Combine the dry output with one fresh positive and one negative replay."""
    _stereo(dry)
    y = checked_render(dry,lambda _:mixed["original"])
    centered,_ = response(mixed,alone,"beat")
    return _emit(dry,y,.5*(centered+y[1]))


def separate(wave,render_many):
    """Candidate alone. No reference source, target label or runtime fit."""
    x = _stereo(wave)
    c = synthetic()[0]
    only = dict(zero=np.zeros_like(c),beat_plus=c.copy(),beat_minus=-c)
    trials = dict(original=x,beat_plus=x+c,beat_minus=x-c)
    def render(rows):
        waves = [v.copy() for v in rows.values()]
        results = render_many(waves)
        return {k:checked_render(v,lambda _,t=y:t) for (k,v),y in zip(rows.items(),results,strict=True)}
    return half_step(x,render(trials),render(only))


def comparisons(trials,mixed,alone,gain):
    if (tuple(trials)!=MIXED or tuple(mixed)!=MIXED or tuple(alone)!=ALONE
            or not 1.<=gain<=GAIN_LIMIT):
        raise ValueError("Incomplete replay")
    dry,y = trials["original"],mixed["original"]
    def emit(b):
        return _emit(dry,y,b)
    outputs = {"original":y,"half":half_step(dry,mixed,alone)}
    odd = {}
    for k in KINDS:
        even,odd[k] = response(mixed,alone,k)
        if k=="beat":
            outputs["full"] = emit(even)
            outputs["uncentred"] = emit(.5*(mixed["beat_plus"][1].astype(np.float64)
                                               + mixed["beat_minus"][1]))
        else:
            outputs[k] = emit(even)
    outputs["gain"] = emit(mixed["gain"][1].astype(np.float64)/gain)
    return outputs,odd
