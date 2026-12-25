# LOADEEG

`loadeeg` reads a Neuroscan epoch `.eeg` file and returns its signal and per-sweep metadata tuple `(signal, accept, types, reaction_times, responses, channel_names, points, sweeps, sampling_rate, xmin, xmax)`.

```python
from eeglab_neuroscanio import loadeeg

signal, accept, types, rts, responses, names, points, sweeps, srate, xmin, xmax = loadeeg("epochs.eeg")
```

Channel and trial subset options (`chanlist`, `triallist`, `typerange`, `accepttype`, `rtrange`, `responsetype`) use 1-based indices matching EEGLAB. Sample precision (`format`) accepts `"auto"`, `"short"`, or `"int32"`. Incomplete trailing sweeps in truncated files are discarded with a warning.

See also: `pop_loadeeg`, `loadcnt`, `pop_loadcnt`
