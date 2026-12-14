"""Match the reference waveform on ordinary music and one physical intervention per cut."""
import math
import torch

SPECTRAL_FRACTION = .15
NATURAL_WEIGHT = .8
FLOOR = .001
FFT_SIZE = 2048
STEPS = 1120
RAMP = 40
PEAK = .0025
END = .0002


def learning_rate(step):
    if type(step) is not int or step<1 or step>STEPS:
        raise ValueError("Unexpected optimizer step")
    if step<=RAMP:
        return PEAK*step/RAMP
    t = (step-RAMP)/(STEPS-RAMP)
    return END+.5*(PEAK-END)*(1+math.cos(t*math.pi))


def spectral(x):
    """A training-only complex transform. Compress amplitudes with finite slope at zero."""
    if x.size(-1)%FFT_SIZE or x.size(-1)<FFT_SIZE:
        raise ValueError("Incomplete transform window")
    # Half-overlapping frames cover each registered training crop without padding.
    frames = x.unfold(-1,FFT_SIZE,FFT_SIZE//2)
    z = torch.fft.rfft(frames*torch.hann_window(FFT_SIZE,device=x.device,dtype=x.dtype),norm="ortho")
    return z*(z.real.square()+z.imag.square()+1.e-8).pow(-.25)


def power(x):
    return x.square().mean((-1,-2))


def frequency_error(a,b):
    x = a-b
    return (x.real.square()+x.imag.square()).mean((-1,-2,-3))


def targets(original,truth,dry):
    if (original.ndim!=4 or original.shape[0]<2 or original.shape[0]%2 or original.shape[1:3]!=(4,2)
            or original.shape!=truth.shape or dry.shape!=original[:,0].shape
            or any(x.dtype!=torch.float32 or x.requires_grad or x.device!=dry.device
                   for x in (original,truth,dry))):
        raise ValueError("Expected pairs of aligned stereo examples and fixed targets")
    reference = spectral(truth)
    baseline = power(original-truth)
    frequency = frequency_error(spectral(original),reference)
    level = power(dry).unsqueeze(1)
    temporal_scale = (baseline+FLOOR*level).clamp_min(1.e-12)
    frequency_scale = (frequency+FLOOR*level.sqrt()).clamp_min(1.e-8)
    return truth,reference,temporal_scale,frequency_scale


def objective(y,prepared):
    """Every example is weighted against the same unmodified three-specialist baseline."""
    truth,reference,time_scale,freq_scale = prepared
    if y.shape!=truth.shape or y.dtype!=truth.dtype or y.device!=truth.device:
        raise ValueError("Changed training output geometry")
    wave = torch.log1p(4.*power(y-truth)/time_scale)
    freq = torch.log1p(4.*frequency_error(spectral(y),reference)/freq_scale)
    combined = (1.-SPECTRAL_FRACTION)*wave + SPECTRAL_FRACTION*freq
    natural,guard = combined[::2].mean(),combined[1::2].mean()
    return NATURAL_WEIGHT*natural + (1.-NATURAL_WEIGHT)*guard, natural, guard
