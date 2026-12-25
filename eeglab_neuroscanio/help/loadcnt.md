# LOADCNT

`loadcnt` reads a continuous Neuroscan `.cnt` recording into a low-level CNT dictionary containing `header`, `electloc`, `data`, `event`, `dataformat`, `ldnsamples`, `labels`, `Teeg`, and `tag`.

```python
from eeglab_neuroscanio import loadcnt

cnt = loadcnt("recording.cnt", dataformat="auto")
```

Data are channel-major and scaled to microvolts by default (`scale="on"`). Use `sample1` for a zero-based starting sample or `t1` for a starting time in seconds. `ldnsamples` overrides `lddur`. Set `precision="double"` for 64-bit floating-point output or pass a `.fdt` path as `memmapfile` for disk-backed 32-bit output.

See also: `pop_loadcnt`, `loadeeg`, `pop_loadeeg`
