from collections import defaultdict
import numpy as np
from obspy import UTCDateTime
from obspy.core.event import Pick

def get_array_metrics(array):
    # Use only unmasked values
    if isinstance(array, np.ma.MaskedArray):
        x = array[~array.mask]
    else:
        x = array
    # Use only finite values
    fmask = [np.isfinite(_x) for _x in x]
    x = x[fmask]
    # Number of finite, non-masked samples
    n = len(x)
    # Number of unique, finite, non-masked values
    b = len(np.unique(x))
    # Requre 6 data
    if n >= 6:
        # Mean
        u = np.mean(x, dtype=np.float32)
        # StDev
        o = np.std(x, dtype=np.float32)
        # Deviations
        d = np.float32(x - u)
        # Skewness
        s = np.sum(d**3)/(n*o**3)
        # Kurtosis
        k = np.sum(d**4)/(n*o**4)
        # Root Mean Squared Deviation
        r = np.sqrt(np.sum(d**2)/n)
        return (n, b, u, o, s, k, r)
    else:
        return (n, b, np.nan, np.nan, np.nan, np.nan, np.nan)

def trace_pick_snr(trace, pick, snr_win, snr_pad):
    if isinstance(pick, UTCDateTime):
        pt = pick
    elif isinstance(pick, Pick):
        pt = pick.time
    
    _trn = trace.slice(starttime=pt - snr_pad - snr_win, endtime=pt - snr_pad).copy()
    _trs = trace.slice(starttime=pt, endtime=pt + snr_win).copy()
    rmsn = np.sqrt(np.mean(np.square(_trn.data)))
    rmss = np.sqrt(np.mean(np.square(_trs.data)))
    if rmsn == 0:
        return 0
    else:
        return rmss/rmsn


def analyze_trace_data(trace, step=30.):
    tr = trace
    # Use sliding window to sample data
    holder = defaultdict(list)
    for _tr in tr.slide(window_length=step, step=step):
        nslc = _tr.id
        n,s,l,c = nslc.split('.')
        t0 = _tr.stats.starttime.strftime('%Y-%m-%dT%H:%M:%S.%f')
        sr = _tr.stats.sampling_rate
        tnpts = _tr.count()
        if isinstance(_tr.data, np.ma.MaskedArray):
            fnpts = len(_tr.data.data) - sum(_tr.data.mask)
        else:
            fnpts = _tr.count()
        # Run statistical measures
        fnpts, nunq_samp, mean_samp, std_samp, skew_samp, kurt_samp, rmsd_samp = get_array_metrics(_tr.data)
        spike_score = abs((rmsd_samp - kurt_samp)*skew_samp)
        # Capture output
        line = [n, s, l, c, t0, sr, tnpts, fnpts,
                nunq_samp, 
                np.round(mean_samp, decimals=4),
                np.round(std_samp, decimals=4),
                np.round(skew_samp, decimals=4),
                np.round(kurt_samp, decimals=4),
                np.round(rmsd_samp, decimals=4),
                np.round(spike_score, decimals=4)]
        
        if 'stats' not in holder.keys():
            for _k in ['network','station','location','channel']:
                holder['stats'].append(_tr.stats[_k])
            # Window centered starttime
            holder['stats'].append(_tr.stats.starttime + step*0.5)
            # Window step reciprocal is new sampling rate
            holder['stats'].append(1./step)
        # Capture metrics
        if tnpts == 0:
            holder['fv'].append(0)
        else:
            holder['fv'].append(fnpts/tnpts)
        holder['nu'].append(nunq_samp)
        holder['su'].append(mean_samp)
        holder['so'].append(std_samp)
        holder['ss'].append(skew_samp)
        holder['sk'].append(kurt_samp)
        holder['sr'].append(rmsd_samp)
        holder['sx'].append(spike_score)

    return holder