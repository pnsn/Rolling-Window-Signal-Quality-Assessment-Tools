# Rolling-Window-Signal-Quality-Assessment-Tools
Short time window seismic signal quality assessment methods

## Development
This set of python methods was developed for parallelized processing of locally stored, 
raw seismic waveform records into miniSEED formatted time series of statistical measures
for non-overlapping short-time-windows. These output traces are inteded to allow efficient
surveilence of seismic data viability on decadal timescales with greater granularity than
metrics reported by the EarthScope MUSTANG service. The derived timeseries do not provide
categorization, but rather, are the starting point for data quality classification workflows.

This module primarily uses statistical moments of windowed data vectors, but also calculates
measurements of the fraction of finite-valued, non-masked data samples in each window, the number
of unique sample values in each window, the root mean square deviation of samples, defined as:

$$ RMSD(\underline{x}) = \sqrt{\frac{\Sigma_{i=1}^{N} x_i^2}{N}} $$

and a derived "spike score" defined as:  

$$ Spike(\underline{x}) = | (RMSD(\underline{x}) - Kurtosis(\underline{x})) * skewness(\underline{x}) |$$

This metric uses the Pearson definition of kurtosis and leverages the general covariance of
RMSD and kurtosis in typical earthquake signals (i.e., those with a coda), tending to increase the magnitude
of the first term in the presence of spike-like signals and/or step-like features. The spike score is scaled by
skewness to suppress metric response to impulsive, but otherwise unskewed sample distributions characteristic of
high-frequency seismic signals and those lacking strong codas. 

## Authorship  
This code base was developed by N. Stevens in collaboration with A. Hutko and the 
Pacific Northwest Seismic Network, Scientific Products team.

## License  
This repository is distributed under the attached Creative Commons 0 version 1.0 license.  