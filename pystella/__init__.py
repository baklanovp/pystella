__author__ = 'bakl'

__all__ = ['fit', 'model', 'phys', 'rf', 'util']

from . import velocity as vel
from .fit import FitLc, FitMCMC, FitMPFit, mpfit
from .model import (
    AZ,
    Mesa,
    PreSN,
    Snec,
    Supremna,
    SupremnaIonHistory,
    SupremnaShockWaveDetail,
)
from .model import sn_eve as eve
from .model.h5stella import H5Fh, H5Stella
from .model.SneSpace import SneSpace

# classes
from .model.stella import Stella
from .rf import band, extinction
from .rf import light_curve_func as lcf
from .rf import light_curve_plot as lcp
from .rf.band import Band, BandUni
from .rf.extinction import reddening, reddening_z
from .rf.lc import LightCurve, SetLightCurve
from .rf.light_curve_func import curves_read, curves_read_mix, curves_save

# functions
# Collections
from .rf.light_curve_plot import curves_plot, linestyles_extend
from .rf.rad_func import Flux2MagAB, Lum2MagBol, MagAB2Flux, MagBol2Lum
from .rf.reddening import LawFitz, LawPei, ReddeningLaw
from .rf.spectrum import SeriesSpectrum, Spectrum, SpectrumDilutePlanck, SpectrumPlanck
from .rf.star import Star
from .rf.ts import SetTimeSeries, TimeSeries
from .util import callback as cb
from .util import ls
from .util import path_misc as path
from .util.arr_dict import first
from .util.path_misc import get_model_names
from .util.phys_var import cosmology_D_by_z, phys
from .util.reader_table import curves2table, read_obs_table_header, table2curves
from .util.string_misc import str2interval
