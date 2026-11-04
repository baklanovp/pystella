import numpy as np


class TimeSeries:
    """Data of f(t)"""

    def __init__(self, name, time, values, errs=None, tshift=0.):
        self._name = name
        self._t = np.array(time, copy=True)
        self._v = np.array(values, copy=True)
        self._e = None
        self._tshift = tshift
        if errs is not None:
            self._e = np.array(errs, copy=True)

    @property
    def Name(self):
        return self._name

    @property
    def tshift(self):
        return self._tshift

    @tshift.setter
    def tshift(self, shift):
        self._tshift = shift

    @property
    def T(self):
        return self._t

    @property
    def Time(self):
        return self.T + self.tshift

    @property
    def TimeMin(self):
        return np.min(self.Time)

    @property
    def TimeMax(self):
        return np.max(self.Time)

    @property
    def Length(self):
        # print("{}: {}".format(type(self.V), self.V))
        return len(self)
        # print("{}: {}".format(type(self.T), self.T))
        # return len(self.T)

    def __len__(self):
        return len(self.V)

    @property
    def V(self):
        return self._v

    @V.setter
    def V(self, value):
        self._v = value

    @property
    def IsErr(self):
        return self._e is not None

    @property
    def Err(self):
        if self.IsErr:
            return self._e
        else:
            return np.zeros(self.Length)

    @property
    def Tmin(self):
        return np.min(self.T)

    @property
    def Tmax(self):
        return np.max(self.T)

    @property
    def TVmax(self):
        idx = np.argmin(self.V)
        return self.T[idx]

    @property
    def TimeVmax(self):
        idx = np.argmin(self.V)
        return self.Time[idx]

    def TimeVmaxInterp(self, window_length=7, polyorder=2):
        from scipy.signal import savgol_filter
        #  smooth spectra
        flux_smooth = savgol_filter(self.V, window_length=window_length, polyorder=polyorder)
        # interpolation
        xx = np.linspace(self.TimeMin, self.TimeMax, 1000)
        yy = np.interp(xx, self.Time, flux_smooth)
        idx = np.argmin(yy)
        return xx[idx], yy[idx]

    @classmethod
    def Merge(cls, ts1, ts2):
        if ts1.Name != ts2.Name:
            raise ValueError(f"Merging is possible only for the same filters: {ts1.Name} VS {ts2.Name}")
        nm = ts1.Name
        t = np.concatenate((ts1.Time, ts2.Time))
        v = np.concatenate((ts1.V, ts2.V))

        sorti = np.argsort(t)
        time = t[sorti]
        values = v[sorti]

        errs = None
        if ts1.IsErr and ts2.IsErr:
            e = np.concatenate((ts1.Err, ts2.Err))
            errs = e[sorti]
        res = TimeSeries(nm, time, values, errs=errs)
        return res

    def copy(self, name=None, f=None):
        errs = None
        if name is None:
            name = self.Name

        if f is not None:
            is_good = np.where(f(self))
            # is_good = np.where((self.Time >= tlim[0]) & (self.Time <= tlim[1]))
            t = self.T[is_good]
            v = self.V[is_good]
            if self.IsErr:
                errs = self.Err[is_good]
        else:
            t = self.T
            v = self.V
            if self.IsErr:
                errs = self.Err

        type_ts = type(self)
        new = type_ts(name, t, v, errs)
        new.tshift = self.tshift
        return new


class SetTimeSeries:
    """Set of the TimeSeries"""

    def __init__(self, name='SetTimeSeries'):
        from collections import OrderedDict
        """Creates a Set of TimeSeries."""
        self._name = name
        # self._set = {}
        self._set = OrderedDict()
        self._loop = 0

    @property
    def Name(self):
        return self._name

    @Name.setter
    def Name(self, v):
        self._name = v

    # check common time
    @property
    def IsCommonTime(self):
        if self.Length == 0:
            return False
        if self.Length == 1:
            return True
        t = self.TimeCommon
        # comparison with all LC
        for ts in self:
            if not np.array_equal(ts.Time, t):
                return False
        return True

    # @IsCommonTime.setter
    # def IsCommonTime(self, v):
    #     self._is_common_time = v

    @property
    def Set(self):
        return self._set

    @property
    def Length(self):
        return len(self._set)

    @property
    def Names(self):
        if len(self.Set) == 0:
            raise ValueError('There are no bands in SetLightCurve.')
        # for name, lc in self.Set.items():
        #     yield lc.Band
        res = (name for name, ts in self.Set.items())
        return res

    @property
    def TimeCommon(self):
        if len(self.Set) == 0:
            raise ValueError('There are no bands in SetLightCurve.')
        lc = next(iter(self.Set.values()))
        return lc.Time

    @property
    def Tmin(self):
        res = [ts.Tmin for name, ts in self.Set.items()]
        return min(res)

    @property
    def Tmax(self):
        res = [ts.Tmax for name, ts in self.Set.items()]
        return max(res)

    @property
    def TimeMin(self):
        res = [ts.TimeMin for name, ts in self.Set.items()]
        return min(res)

    @property
    def TimeMax(self):
        res = [ts.TimeMax for name, ts in self.Set.items()]
        return max(res)

    def IsName(self, name):
        return name in self.Names

    # for cycle
    def __getitem__(self, nm):
        return self.Set[nm]

    # def __iter__(self):
    #     self._loop = 0
    #     return self
    def __iter__(self):
        for ts in self.Set.values():
            yield ts

    def __len__(self):
        return len(self.Set)

    def add(self, ts):
        self._set[ts.Name] = ts

    def pop(self, name):
        return self._set.pop(name, None)

    def get(self, bn, default=None):
        for n, ts in self.Set.items():
            if n == bn:
                return ts
        return default

    def set_tshift(self, tshift):
        for n, ts in self.Set.items():
            ts.tshift = tshift
