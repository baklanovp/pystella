##
#  Plot from file
##

import logging
import os

import pystella.util.reader_table as rtbl
from pystella.velocity import SetVelocityCurve, VelocityCurve, VelocityException

logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)


def vels_plot(vels, ax, fname='', **kwargs):
    marker = kwargs.get('marker', 'o')
    markersize = kwargs.get('markersize', 9)
    color = kwargs.get('color', None)
    vnorm = kwargs.get('vnorm', 1e8)

    if type(ax) is tuple:
        ax = ax[1]

    for vel_o in vels:
        x = vel_o.Time
        y = vel_o.Vel / vnorm
        print(f'{vel_o.Name} {fname}', y)
        if vel_o.IsErr:
            yyerr = abs(vel_o.Err) / vnorm
            ax.errorbar(x, y, label=f'{vel_o.Name} {fname}', yerr=yyerr, fmt=marker,
                        color=color, ls='')
        else:
            ax.plot(x, y, label=f'{vel_o.Name} {fname}', color=color, ls='',
                    marker=marker, markersize=markersize)
    ax.set_ylabel(f'Velocity [{vnorm / 1e5:.0e} km/s]')
    ax.legend(loc=0)


def plot(ax, dic=None, colt=('time', 'JD', 'MJD')):
    """
    Plot points from dat-files. Format fname:marker:jd_shift:mshift
    Header should be:  time  U [errU]  B [errB]  ...
    :param ax:
    :param dic:
    :param colt:
    :return:
    """

    if isinstance(ax, (list, tuple)):
        ax = ax[1]
    
    if dic is None:
        dic = {}
    cname = dic.get('cname', 'Vel')
    fname = dic.get('fname', None)
    tshift = dic.get('tshift', 0.)
    vshift = dic.get('vshift', 1e8)  # default in units of 1000 km/s
    is_load = dic.get('is_load', True)
    marker = dic.get('marker', 'o')


    arg = dic.get('args', [])
    if len(arg) > 0:
        fname = arg.pop(0)
        fname = os.path.expanduser(fname)
    if len(arg) > 0:
        marker = arg.pop(0)
    if len(arg) > 0:
        tshift = float(arg.pop(0))
    if len(arg) > 0:
        vshift = float(arg.pop(0))
    dic['marker'] = marker
    dic['tshift'] = tshift
    dic['vshift'] = vshift

    logger.info(f"Plot {fname} [{marker}]  jd_shift={tshift}  mshift={vshift}")

    # read data
    if is_load:
        vels = load({'args': [fname, tshift, vshift]}, colt=colt)
        # vel_o = first(vels)
    else:
        tbl, cols_data = rtbl.read_obs_table_header(fname, is_out=True)
        vel_o = tbl2vel(tbl, cname, colt, vshift)
        vel_o.tshift = tshift
        vels_o = SetVelocityCurve(f"Vel-{fname}")
        vels_o.add(vel_o)

    # print(ax)
    # ax2 = ax.twinx()
    vels_plot(vels, ax, fname=fname, **dic)
    # ax2.set_ylim(ax.get_ylim())

def load(dic=None, colt=('time', 'JD', 'MJD')):
    """
    Load points from dat-files.
    :return SetLightCurves:
    """
    if dic is None:
        dic = {}
    is_debug = dic.get('is_debug', False)
    cnames = ('Vel', 'vHeI', 'vFeII', 'vHa', 'vHb', 'vHg')
    cnames += ('vFe4924', 'vFe5018', 'vFe5169')
    # cnames = ('Vel', 'vHeI', 'vFeII', 'vHa', 'vHb', 'vHg', 'Vel*', 'vel*', )
    cpatterns = ('Vel*', 'vel*')

    fname = None
    tshift = 0.
    vshift = 1.
    arg = []

    if 'args' in dic:
        arg = dic['args']

    if len(arg) > 0:
        fname = arg.pop(0)
        fname = os.path.expanduser(fname)
    if len(arg) > 0:
        s = arg.pop(0)
        if isinstance(s, (int, float)):
            tshift = s
        elif s.isnumeric():
            tshift = float(s)
        elif len(arg) > 0:
            tshift = float(arg.pop(0))
    if len(arg) > 0:
        vshift = float(arg.pop(0))

    logger.info(f"Load {fname} tshift={tshift}  vshift={vshift}")
    # print("cnames: {0} }".format(cnames))

    # read data
    # tbl = read_table_header_float(fname)
    tbl, cols_data = rtbl.read_obs_table_header(fname, colt=colt, include_names=cnames,
                                                include_patterns=cpatterns, is_out=is_debug)

    vels_o = SetVelocityCurve(f"Vel-{fname}")
    for i, cname in cols_data.items():
        vel_o = tbl2vel(tbl, cname, colt, vshift)
        vels_o.add(vel_o)

    vels_o.set_tshift(tshift)
    return vels_o


def tbl2vel(tbl, cname, colt, vshift):
    for nm in colt:
        if nm in tbl.dtype.names:
            time = tbl[nm]
            break
    else:
        raise VelocityException("The table should contain a column with name in [{0}]".
                                format(', '.join(colt)))
    values = tbl[cname] * vshift
    # filter
    mask = values > 0
    t = time[mask]
    v = values[mask]

    for err_name in (prefix + cname for prefix in rtbl.err_prefix):
        if err_name in tbl.dtype.names:
            err = tbl[err_name]
            e = err[mask]
            vel_o = VelocityCurve(cname, t, v, e)
            break
    else:
        vel_o = VelocityCurve(cname, t, v)

    return vel_o
