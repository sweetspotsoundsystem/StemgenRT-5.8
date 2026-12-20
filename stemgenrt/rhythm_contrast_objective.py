"""Supervise a correction orthogonal to the combined Drums and Bass track."""
import torch

from . import specialist_exchange_objective as common

GUARD_FLOOR = 1.e-7
BALANCE_WEIGHT = .55
OVERRUN_WEIGHT = .30
NATURAL_WEIGHT = common.NATURAL_WEIGHT
POWER = common.power


def residual(signals,truth):
    return .5*((signals[:,0]-truth[:,0])-(signals[:,1]-truth[:,1]))


def targets(prior,truth,dry):
    """All denominators and targets depend only on the frozen joint filter and fixed reference."""
    if (prior.ndim!=4 or prior.shape[:3]!=(4,4,2) or prior.size(-1)<common.FFT_SIZE
            or prior.shape!=truth.shape or dry.shape!=prior[:,0].shape
            or any(v.dtype!=torch.float32 or v.requires_grad or v.device!=prior.device for v in (prior,truth,dry))):
        raise ValueError("Expected two ordinary excerpts, one control and one transition")
    truth = truth[:,:2]
    before = prior[:,:2]
    spectral = common.spectral(truth)
    wave = POWER(before-truth)
    level = POWER(dry)[:,None]
    spectral_power = common.frequency_error(common.spectral(before),spectral)
    floor = level*common.FLOOR
    # The established batch puts the isolation or mute at position one.
    floor[1] = level[1]*GUARD_FLOOR
    norm = (wave+floor).clamp_min(1.e-12)
    scale = (spectral_power+common.FLOOR*level.sqrt()).clamp_min(1.e-8)
    balance = (POWER(residual(before,truth))+floor[:,0]).clamp_min(1.e-12)
    return truth,spectral,norm,scale,balance,torch.log1p(4.*wave/norm)


def objective(y,prepared,arm):
    """Use the same loss for the two controls and the joint head."""
    from .rhythm_contrast import ARMS
    truth,reference,norm,scale,balance,baseline = prepared
    if (arm not in ARMS or y.shape!=(4,4,2,truth.size(-1)) or y.device!=truth.device
            or y.dtype!=torch.float32):
        raise ValueError("Expected four matched stereo estimates")
    pair = y[:,:2]
    wave = torch.log1p(4.*POWER(pair-truth)/norm)
    freq = torch.log1p(4.*common.frequency_error(common.spectral(pair),reference)/scale)
    margin = (wave-baseline).clamp_min(0.).mean(1)
    contrast = torch.log1p(4.*POWER(residual(pair,truth))/balance)
    weight = common.SPECTRAL_FRACTION
    signals = ((1.-weight)*wave+weight*freq).mean(1)
    value = BALANCE_WEIGHT*contrast+(1.-BALANCE_WEIGHT)*signals+OVERRUN_WEIGHT*margin
    natural,guard = value[::2].mean(),value[1::2].mean()
    return NATURAL_WEIGHT*natural+(1.-NATURAL_WEIGHT)*guard,natural,guard
