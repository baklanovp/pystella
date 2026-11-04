import numpy as np
from sklearn import gaussian_process
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)

from pystella.rf.lc import LightCurve, SetLightCurve


class FitGP:
    """
    #  Gaussian process
    """

    @staticmethod
    def fit_curves(curves, times=None, Ntime=None, is_RBF=False):
        """
        Compute gaussian process for the Set of Light Curves and return new  Set of LCs with approximated magnitudes
        :param curves: Initial light curves
        :param times: new time points  [optional, None]
        :param Ntime: number point for linspace(min(t), max(t), Ntime) [optional, None]
        :param is_RBF: use RationalQuadratic in the kernel
        :return:
        """

        res = SetLightCurve(curves.Name+'_gp')
        for lc in curves:
            lc_new, gp = FitGP.fit_lc(lc, times=times, Ntime=Ntime, is_RBF=is_RBF)
            res.add(lc_new)
        return res

    @staticmethod
    def fit_lc(lc, times=None, Ntime=None, is_RBF=False):
        """
        Compute gaussian process for the light curve and return new  LC with approximated magnitudes
        :param lc: Initial light curve
        :param times: new time points  [optional, None]
        :param Ntime: number point for linspace(min(t), max(t), Ntime) [optional, None]
        :param is_RBF: use RationalQuadratic in the kernel
        :return:
        """
        if is_RBF:
            gp = FitGP.lc2gpRBF(lc)
        else:
            gp = FitGP.lc2gp(lc)

        if times is None:  # new time points
            times = lc.Time

        if Ntime is not None:
            times = np.linspace(min(times), max(times), Ntime)

        if type(times) is not np.ndarray:
            times = np.array(times)

        if times.ndim == 2:
            X_samples = times
        else:
            X_samples = times.reshape(-1, 1)  # 2D array

        # Make the prediction on the meshed x-axis (ask for MSE as well)
        y_pred, sigma = gp.predict(X_samples, return_std=True)
        return LightCurve(lc.Band, times, y_pred, sigma), gp

    # def fit_lc(lc, Ntime=None):
    #     t = lc.Time
    #     y = lc.Mag
    #     y = np.asarray(y, dtype=float)
    #     yerr = lc.MagErr
    #
    #     kernel = ConstantKernel() + Matern(length_scale=2, nu=3 / 2) + WhiteKernel(noise_level=1)
    #     alpha = yerr ** 2
    #     gp = gaussian_process.GaussianProcessRegressor(kernel=kernel, alpha=alpha)
    #     X_obs = t.reshape(-1, 1)
    #     gp.fit(X_obs, y)
    #
    #     if Ntime is not None:  # new time points
    #         t_new = np.linspace(min(t), max(t), Ntime)
    #         X_samples = t_new.reshape(-1, 1)  # np.array(t_new, ndmin = 2).T
    #     else:
    #         t_new = t
    #         X_samples = X_obs
    #
    #     # Make the prediction on the meshed x-axis (ask for MSE as well)
    #     y_pred, sigma = gp.predict(X_samples, return_std=True)
    #     return LightCurve(lc.Band, t_new, y_pred, sigma), gp

    @staticmethod
    def lc2gp(lc):
        t = lc.Time
        y = lc.Mag
        y = np.asarray(y, dtype=float)
        yerr = lc.MagErr

        time_scale = t[-1] - t[0]
        data_scale = np.max(y) - np.min(y)
        noise_std = np.median(yerr)

        length_scale = max(2., min(50., 0.1 * time_scale))

        # Задаем масштаб по вертикали (С) и ядро Матерна 5/2 для времени
        # kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=20.0, length_scale_bounds=(1.0, 100.0), nu=2.5)
        # Здесь length_scale=20.0 означает, что характерное время изменения блеска измеряется десятками дней.

        kernel = ConstantKernel(0.1) \
                 + Matern(length_scale=length_scale, nu=3./2., length_scale_bounds=(3.0, 50.0)) \
                 + WhiteKernel(noise_level=noise_std**2)
        alpha = (yerr / y) ** 2  # yerr ** 2
        gp = gaussian_process.GaussianProcessRegressor(kernel=kernel, alpha=alpha, n_restarts_optimizer=10)
        X_obs = t.reshape(-1, 1)
        gp.fit(X_obs, y)
        return gp

    @staticmethod
    def lc2gpRBF(lc, long_term_length_scale=None, short_term_length_scale=None,
                 noise_level=None):
        """
        See https://github.com/ipashchenko/ogle/blob/master/lc.py
        """

        t = lc.Time
        y = lc.Mag
        y = np.asarray(y, dtype=float)
        yerr = lc.MagErr

        # data = self.data[['mjd', 'mag', 'err']]
        # data = np.atleast_2d(data)
        # time = data[:, 0] - data[0, 0]
        # time = np.atleast_2d(time).T
        #
        time_scale = t[-1] - t[0]
        data_scale = np.max(y) - np.min(y)
        noise_std = np.median(yerr)

        if long_term_length_scale is None:
            long_term_length_scale = 0.5 * time_scale

        if noise_level is None:
            noise_level = noise_std

        # k1 = data_scale ** 2 * RBF(length_scale=long_term_length_scale)
        # k2 = 0.1 * data_scale * \
        #      RBF(length_scale=pre_periodic_term_length_scale) * \
        #      ExpSineSquared(length_scale=periodic_term_length_scale,
        #                     periodicity=periodicity)
        # k3 = WhiteKernel(noise_level=noise_level ** 2,
        #                  noise_level_bounds=(1e-3, 1.))
        # kernel = k1 + k2 + k3
        # gp = GaussianProcessRegressor(kernel=kernel,
        #                               alpha=(yerr / y) ** 2,
        #                               normalize_y=True,
        #                               n_restarts_optimizer=10)

        if long_term_length_scale is None:
            long_term_length_scale = 0.5 * time_scale

        if short_term_length_scale is None:
            short_term_length_scale = 0.05 * time_scale

        if noise_level is None:
            noise_level = noise_std

        k1 = data_scale ** 2 * \
             RationalQuadratic(length_scale=long_term_length_scale)
        k2 = 0.1 * data_scale * RBF(length_scale=short_term_length_scale)
        k3 = WhiteKernel(noise_level=noise_level ** 2,
                         noise_level_bounds=(1e-3, np.inf))
        kernel = k1 + k2 + k3
        gp = GaussianProcessRegressor(kernel=kernel,
                                      alpha=(yerr / y) ** 2,
                                      normalize_y=True)

        X_obs = t.reshape(-1, 1)
        gp.fit(X_obs, y)
        return gp
