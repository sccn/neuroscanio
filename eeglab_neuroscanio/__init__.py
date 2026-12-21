"""Import Neuroscan .CNT and .EEG binary recordings into EEGPrep."""

from eeglab_neuroscanio.loadcnt import loadcnt
from eeglab_neuroscanio.loadeeg import loadeeg
from eeglab_neuroscanio.pop_loadcnt import pop_loadcnt
from eeglab_neuroscanio.pop_loadeeg import pop_loadeeg

__all__ = ["loadcnt", "loadeeg", "pop_loadcnt", "pop_loadeeg"]
