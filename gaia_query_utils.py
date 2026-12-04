import os

import socket, time

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, Column
from astropy.utils.data import conf as data_conf
from astroquery.vizier import Vizier#, conf as vizier_conf
from astroquery.gaia import Gaia

from requests.exceptions import HTTPError

import pyvo


VIZIER_SERVERS = ['vizier.cds.unistra.fr',    # France (main)
                  'vizier.cfa.harvard.edu'#,   # US
                  #'vizier.hia.nrc.ca',        # Canada (CADC)
                  #'vizier.nao.ac.jp',         # Japan (ADAC)
                  #'vizier.iucaa.in'           # India
                 ]

# user-facing name -> (VizieR catalogue ID, ESA archive table, release label)
GAIA_RELEASES = {
    'GAIADR1':  ('I/337/gaia',    'gaiadr1.gaia_source', 'DR1'),
    'GAIADR2':  ('I/345/gaia2',   'gaiadr2.gaia_source', 'DR2'),
    'GAIADR3':  ('I/355/gaiadr3', 'gaiadr3.gaia_source', 'DR3'),
}

PARTNER_TAPS = [   # (tap url, {release: table name})
    ('https://gaia.ari.uni-heidelberg.de/tap',
     {'DR2': 'gaiadr2.gaia_source', 'DR3': 'gaiadr3.gaia_source'}),   # DR3 name unverified; DR1 not checked
]

MAG_ERR_FACTOR = 2.5 / np.log(10.)   # flux_over_error -> mag error


def _release(catname):
    key = catname.upper().replace('-', '').replace('_', '')
    if key not in GAIA_RELEASES:
        raise ValueError(f"Unknown Gaia release '{catname}'. Use one of GAIA-DR1, GAIA-DR2, GAIA-DR3.")
    return GAIA_RELEASES[key]


def server_reachable(host, port=443, timeout=5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_coord(obj, timeout=60):
    """Fallback only (when the galaxy centre is not passed directly)."""
    with data_conf.set_temp('remote_timeout', timeout):
        return SkyCoord.from_name(obj)


def _launch_with_retry(q, tries=4, wait=60):
    for k in range(tries):
        try:
            return Gaia.launch_job_async(q).get_results()
        except HTTPError as err:
            print(f"ESA archive error (try {k+1}/{tries}): {err}")
            if k < tries - 1:
                time.sleep(wait * (k + 1))
    raise RuntimeError("ESA Gaia archive not available after several attempts. "
                       "Retry later or wait for VizieR to be back.")


def _vizier_cone(coord, radius, vizier_id, release, attempts=2):
    cols = ['*'] if release == 'DR1' else ['*', 'E(BR/RP)']
    for srv in VIZIER_SERVERS:
        if not server_reachable(srv):
            print(f"VizieR server {srv} not reachable, trying next one")
            continue
        #vizier_conf.server = srv
        for k in range(attempts):
            try:
                res = Vizier(columns=cols, catalog=vizier_id, row_limit=-1, timeout=60,
                    vizier_server=srv).query_region(coord, radius=radius)
                need = {'RA_ICRS', 'DE_ICRS', 'Gmag'} if release == 'DR1' else \
                       {'RA_ICRS', 'DE_ICRS', 'Gmag', 'BPmag', 'RPmag', 'e_Gmag', 'e_BPmag', 'e_RPmag'}
                for t in res:
                    if len(t) > 0 and need.issubset(t.colnames):
                        print(f"Gaia {release} retrieved from VizieR ({srv})")
                        return t
                print(f"{srv}: no usable Gaia table in the result (mirror incomplete?)")
                break
            except Exception as err:
                print(f"VizieR query failed on {srv} (attempt {k+1}): {err}")
                time.sleep(5)
    return None


def _run_adql(q, tap_url=None, maxrec=500000):
    if tap_url is None:
        return _launch_with_retry(q)                       # ESA via astroquery
    t = pyvo.dal.TAPService(tap_url).run_sync(q, maxrec=maxrec).to_table()
    if len(t) >= maxrec:
        raise RuntimeError(f"{tap_url}: result reached maxrec={maxrec}, possibly truncated")
    return t


def _esa_cone(coord, radius, table, release, tap_url=None):
    c = coord.icrs
    cone = (f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', "
            f"{c.ra.deg:.8f}, {c.dec.deg:.8f}, {radius.to_value(u.deg):.6f}))")
    if release == 'DR1':      # DR1: G band only, no BP/RP
        q = (f"SELECT ra, dec, phot_g_mean_mag, phot_g_mean_flux, phot_g_mean_flux_error "
             f"FROM {table} WHERE {cone} AND phot_g_mean_flux > 0")
    else:
        q = (f"SELECT ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
             f"phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error, "
             f"phot_rp_mean_flux_over_error, phot_bp_rp_excess_factor "
             f"FROM {table} WHERE {cone} "
             f"AND phot_g_mean_mag IS NOT NULL AND phot_bp_mean_mag IS NOT NULL "
             f"AND phot_rp_mean_mag IS NOT NULL AND phot_bp_rp_excess_factor IS NOT NULL "
             f"AND phot_g_mean_flux_over_error > 0 AND phot_bp_mean_flux_over_error > 0 "
             f"AND phot_rp_mean_flux_over_error > 0")
    Gaia.ROW_LIMIT = -1
    
    #t = Gaia.launch_job_async(q).get_results()
    #t = _launch_with_retry(q)   # job launched with growing wait time
    t = _run_adql(q, tap_url)

    tbl = Table()
    tbl['RA_ICRS'], tbl['DE_ICRS'] = t['ra'], t['dec']
    tbl['Gmag'] = t['phot_g_mean_mag']
    
    if release == 'DR1':
        tbl['e_Gmag'] = Column(MAG_ERR_FACTOR * np.asarray(t['phot_g_mean_flux_error'], float)
                               / np.asarray(t['phot_g_mean_flux'], float), unit=u.mag)
    else:
        tbl['BPmag'], tbl['RPmag'] = t['phot_bp_mean_mag'], t['phot_rp_mean_mag']
        for band, col in (('G', 'g'), ('BP', 'bp'), ('RP', 'rp')):
            tbl[f'e_{band}mag'] = Column(MAG_ERR_FACTOR /
                                         np.asarray(t[f'phot_{col}_mean_flux_over_error'], float), unit=u.mag)
        tbl['E(BR/RP)'] = t['phot_bp_rp_excess_factor']
    print(f"Gaia {release} retrieved from the ESA archive")
    
    return tbl


def query(catname, obj=None, obj_coord=None, radius=1*u.deg, force_esa=False):
    """Returns a list with one table (VizieR column names), so result[0] keeps working."""
    
    vizier_id, esa_table, release = _release(catname)
    if obj_coord is None:
        obj_coord = resolve_coord(obj)
    force_esa = force_esa or os.environ.get('GAIA_FORCE_ESA') == '1'
    tbl = None if force_esa else _vizier_cone(obj_coord, radius, vizier_id, release)
    
    if tbl is None:
        try:
            print("VizieR unavailable: querying the ESA Gaia archive directly")
            tbl = _esa_cone(obj_coord, radius, esa_table, release)
        except Exception as err:
            print(f"ESA archive failed: {err}")
            for url, tabs in PARTNER_TAPS:
                if release in tabs:
                    try:
                        print(f"Trying partner TAP service {url}")
                        tbl = _esa_cone(obj_coord, radius, tabs[release], release, tap_url=url)
                        break
                    except Exception as err2:
                        print(f"{url} failed: {err2}")
    if tbl is None:
        raise RuntimeError("No Gaia source available (VizieR, ESA, partners).")
    
    return [tbl]