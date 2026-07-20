"""
:script: main.py
:workflows: Short-time-window signal quality assessment processing
:org: Pacific Northwest Seismic Network
:auth: Nathan T. Stevens; Alex Hutko; Scientific Products Team
:maint: PNSN SP Team
:license: CC0 1.0
:purpose: This is a driver script for calculate short-duration,moving window metrics for unprocessed seismic 
timeseries data to be used in subsequent signal quality assessments. These metrics are based on the 
signal statistics used in MUSTANG, but applied on much shorter record samples (e.g., 30 seconds) compared to
the daily reported metrics of MUSTANG.

The workflow largely assumes normally distributed data with a bare-minimum of 30 samples per window.

This driver script does not provide direct assessments of signal quality, rather it conducts the processing
to render a compressed time-series of statistical measures of raw seismic signal recordings that can be
used to diagnose signal viability. Some suggested starting points:

 - low number of unique value counts (e.g., less than 30): may indicate a dead sensor / byte noise, 
    particularly relevant to analog seismic station records.
 - high spike score (derived metric): large differences in signal RMSD and kurtosis tend to accentuate 
    signals like telemetry spikes and non-physical step functions. Multiplying by sample skewness helps
    to suppress metric response to impulsive seismic signals.
 - low viability fraction: indicates data are not present. Useful for identifying choppy signal transimition
    periods as well as preventing repeat queries for missing data.

"""


import os
from pathlib import Path
from collections import defaultdict
import multiprocessing as mp
from functools import partial
import numpy as np
from obspy import UTCDateTime, Stream, Trace
from core import analyze_trace_data






def main(
        waveform_client, 
        nslc_list: list,
        run_t0: UTCDateTime, 
        run_tf: UTCDateTime, 
        window_dt_sec: float = 30.,
        job_dt_sec: float = 24.*3600.,
        save_directory: Path = Path.cwd()/'my_seismic_qc', 
        ncores: int = 10):
    """
    Create mSEED files of moving window statistical measures of input seismic trace
    data on a by-channel basis (nslc_list). Statistical measure names are written as
    updated channel and band codes in each trace's channel code attribute. 

    *.*.*.FV? - Fraction of viable data FV \in [0, 1] calculated as the number of non-masked
        samples over the total number of selected samples (masked and unmasked)
    *.*.*.NU? - Number of unique, non-masked sample values in a window
    *.*.*.SU? - Mean sample value within a window (first statistical moment)
    *.*.*.SO? - Standard deviation of samples within a window (second statistical moment)
    *.*.*.SS? - Skewness of samples within a window (third statistical moment)
    *.*.*.SK? - Kurtosis of sampels within a window (fourth statistical moment)
    *.*.*.SR? - Root mean squared deviation of samples within a window (RMSD)
    *.*.*.SX? - "Spike Score" derived metric calculated as 
        spike_score = abs((rmsd - kurtosis)*skewness)
    
    Each window procues a single value for each of these metrics, which is 
    indexed to the center time of the sampled window.

    """
    DT = job_dt_sec
    T0 = run_t0
    T1 = T0 + DT
    
    os.makedirs(save_directory, exist_ok=True)
    assert hasattr(waveform_client, 'get_waveforms_bulk')
    max_cpu = mp.cpu_count()
    if ncores > max_cpu:
        ncores = max_cpu
    elif ncores < 1:
        raise ValueError('ncores must be positive')
    else:
        ncores = int(ncores)

    nslc_dict = defaultdict(list)
    while T0 + DT <= run_tf:
        bulk = [tuple(_e.split('.') + [T0, T1]) for _e in nslc_list]
        # Get Waveforms
        st = waveform_client.get_waveforms_bulk(bulk)
        print(f'{T0} -- {T1}  {len(st)}')
        # If no data, continue
        if len(st) == 0:
            T0 += DT
            T1 += DT
            continue
        # Merge traces or fail trying
        try:
            st.merge()
        except:
            breakpoint()
        
        # Trim/pad traces to give a sense of completeness
        try:
            st.trim(starttime=T0, endtime= T1, pad=True, fill_value=None)
        except:
            breakpoint()
        
        # Iterate across each NSLC for worker pool assignments
        _worker_fun = partial(analyze_trace_data, step=window_dt_sec)
        # Execute parallelized processing
        with mp.Pool(processes=ncores) as pool:
            nslc_result = pool.map(_worker_fun, st.traces)

        print(f'Saving {T0} - {T1} assessments to disk')
        # Create save directory substructure
        savedir = save_directory/T0.strftime('%Y')
        os.makedirs(savedir, exist_ok=True)
        savesubdir = savedir/T0.strftime('%j')
        os.makedirs(savesubdir, exist_ok=True)
        print(f'in subdir: {savesubdir}')
        # Iterate across dataframes and save to disk
        for _data in nslc_result:
            st_out = Stream()
            stats = _data['stats']
            hdr = dict(zip(['network','station','location','channel','starttime','sampling_rate'], stats))
            _nslc = '.'.join(stats[:4])
            savefile = f"{_nslc}_qc_{STEP_DT:.1f}_sec__{T0.strftime('%Y-%m-%d')}.mseed"
            for _k, _v in _data.items():
                if _k != 'stats':
                    mask = [not np.isfinite(_e) for _e in _v]
                    if any(mask):
                        _data = np.ma.MaskedArray(data=_v, mask=mask, dtype=np.float32)
                    else:
                        _data = np.array(_v, dtype=np.float32)

                    tr_out = Trace(data=_data, header=hdr)
                    tr_out.stats.location = _k.upper()
                    st_out += tr_out

            # Remove masked entries / gaps
            st_out = st_out.split()
            # Write to disk
            st_out.write(str(savesubdir/savefile), format='MSEED')
    
        # Increment up time indexes
        T0 += DT
        T1 += DT

if __name__ == '__main__':
    from obsplus import WaveBank
    # Absolute path to repository root directory
    ROOT = Path(__file__).parent.parent.parent.parent
    SAVE = ROOT/'processed'/'waveforms'/'signal_qc'
    EBBP = ROOT/'data'/'EVENT'/'BANK'

    EXTERNAL_ROOT = Path('/Volumes')/'T7 Shield'/'PNW_Store_Local'
    WBBP = EXTERNAL_ROOT/'data'

    NCORES = 10
    RUN_T0 = UTCDateTime('2002001')
    RUN_TF = UTCDateTime('2025232')
    STEP_DT = 30.
    NSLC_LIST = ['UW.MBW.*.EH?','UW.MBW2.*.HH?','UW.SHUK.*.BH?','UW.SHUK.*.HH?','UW.JCW.*.EHZ']
    waveform_client = WaveBank(WBBP)

    main(
        waveform_client,
        nslc_list=NSLC_LIST,
        run_t0=RUN_T0, 
        run_tf=RUN_TF,
        window_dt_sec=STEP_DT,
        job_dt_sec=24*3600. - 0.001,
        save_directory=SAVE,
        ncores=NCORES)
