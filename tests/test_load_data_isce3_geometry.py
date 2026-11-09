#!/usr/bin/env python3
"""load_data: auto-discovery of ISCE3/Dolphin merged geometry from prep_isce3.

Covers the processor=isce3 path where the geometry options are left at ``auto``
(only ``geomSrcDir`` is configured):
  * prep_isce3 output files are wired back into iDict;
  * explicit user paths are never overridden;
  * stale (not refreshed) and missing files are not wired;
  * a prep_isce3 failure leaves the normal warning behaviour and does not wire;
  * an end-to-end synthetic run (real prep_isce3 + geometry HDF5 write) lists
    ``height`` under "searching geometry files info" and writes geometryGeo.h5.
"""
import os
import sys
import time

import numpy as np
import pytest

# PROJ data dir is not exported in a non-interactive shell; set it before the
# first osgeo/PROJ call (mirrors tests/test_geometry_grid.py).
for _pj in (
    os.path.join(os.path.dirname(os.path.dirname(sys.executable)), 'share', 'proj'),
    os.path.join(os.environ.get('CONDA_PREFIX', ''), 'share', 'proj'),
):
    if os.path.isdir(_pj) and 'PROJ_LIB' not in os.environ:
        os.environ['PROJ_LIB'] = _pj
        os.environ['PROJ_DATA'] = _pj
        break

gdal = pytest.importorskip('osgeo.gdal')
osr = pytest.importorskip('osgeo.osr')
gdal.UseExceptions()

from mintpy import load_data  # noqa: E402
from mintpy.utils import readfile  # noqa: E402

#: template keys populated from prep_isce3 merged geometry
AUTO_GEOM_KEYS = [
    'mintpy.load.demFile',
    'mintpy.load.incAngleFile',
    'mintpy.load.azAngleFile',
    'mintpy.load.shadowMaskFile',
    'mintpy.load.waterMaskFile',
]
MERGED_FILES = {
    'mintpy.load.demFile': 'height.tif',
    'mintpy.load.incAngleFile': 'incidenceAngle.tif',
    'mintpy.load.azAngleFile': 'azimuthAngle.tif',
    'mintpy.load.shadowMaskFile': 'layover_shadow_mask.tif',
}


def _geom_src(tmp_path):
    src = tmp_path / 't124_264305_iw2' / '20210104'
    src.mkdir(parents=True, exist_ok=True)
    return src


def _idict(geom_src, **overrides):
    d = {
        'processor': 'isce3',
        'mintpy.load.metaFile': 'auto',
        'mintpy.load.geomSrcDir': str(geom_src),
        'mintpy.load.demFile': 'auto',
        'mintpy.load.lookupYFile': 'auto',
        'mintpy.load.lookupXFile': 'auto',
        'mintpy.load.incAngleFile': 'auto',
        'mintpy.load.azAngleFile': 'auto',
        'mintpy.load.shadowMaskFile': 'auto',
        'mintpy.load.waterMaskFile': 'auto',
        'mintpy.load.unwFile': 'auto',
        'mintpy.load.corFile': 'auto',
        'mintpy.load.connCompFile': 'auto',
        'mintpy.load.rgOffFile': 'auto',
        'mintpy.load.azOffFile': 'auto',
        'mintpy.load.baselineDir': None,
        'mintpy.load.updateMode': True,
    }
    d.update(overrides)
    return d


def _install_fake_prep(monkeypatch, writer):
    """Monkeypatch cli/prep_isce3.main with a writer(iargs, out_dir)."""
    import mintpy.cli.prep_isce3 as cli_prep

    def fake_main(iargs=None):
        out_dir = iargs[iargs.index('--out-dir') + 1]
        writer(iargs, out_dir)

    monkeypatch.setattr(cli_prep, 'main', fake_main)


def _write_merged(out_dir, names):
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(out_dir, name), 'wb') as f:
            f.write(b'stub')


def test_auto_wire_merged_geometry_for_auto_keys(tmp_path, monkeypatch, capsys):
    geom_src = _geom_src(tmp_path)
    out_dir = geom_src.parent / 'merged_geom'
    _install_fake_prep(monkeypatch,
                       lambda iargs, d: _write_merged(d, MERGED_FILES.values()))

    iDict = _idict(geom_src)
    load_data.prepare_metadata(iDict)
    out = capsys.readouterr().out

    for key, fname in MERGED_FILES.items():
        assert iDict[key] == str(out_dir / fname), key
        assert f'{key} = {out_dir / fname}' in out
    # waterMask is not produced by prep_isce3 for this synthetic case -> stays auto
    assert iDict['mintpy.load.waterMaskFile'] == 'auto'
    assert 'WARNING: merged geometry' not in out


def test_auto_wire_respects_explicit_paths(tmp_path, monkeypatch):
    geom_src = _geom_src(tmp_path)
    out_dir = geom_src.parent / 'merged_geom'
    explicit_dem = str(out_dir / 'height.tif')
    explicit_inc = str(tmp_path / 'my_incidence.tif')
    _install_fake_prep(monkeypatch,
                       lambda iargs, d: _write_merged(d, MERGED_FILES.values()))

    iDict = _idict(geom_src,
                   **{'mintpy.load.demFile': explicit_dem,
                      'mintpy.load.incAngleFile': explicit_inc})
    load_data.prepare_metadata(iDict)

    assert iDict['mintpy.load.demFile'] == explicit_dem
    assert iDict['mintpy.load.incAngleFile'] == explicit_inc
    # keys still at auto are wired
    assert iDict['mintpy.load.azAngleFile'] == str(out_dir / 'azimuthAngle.tif')
    assert iDict['mintpy.load.shadowMaskFile'] == str(out_dir / 'layover_shadow_mask.tif')


def test_auto_wire_skips_stale_and_missing(tmp_path, monkeypatch, capsys):
    geom_src = _geom_src(tmp_path)
    out_dir = geom_src.parent / 'merged_geom'
    os.makedirs(out_dir)
    stale_height = out_dir / 'height.tif'
    stale_height.write_bytes(b'old')
    old_ts = time.time() - 3600
    os.utime(stale_height, (old_ts, old_ts))

    # prep refreshes only incidenceAngle; height stays stale and others missing
    _install_fake_prep(monkeypatch,
                       lambda iargs, d: _write_merged(d, ['incidenceAngle.tif']))

    iDict = _idict(geom_src)
    load_data.prepare_metadata(iDict)
    out = capsys.readouterr().out

    assert iDict['mintpy.load.demFile'] == 'auto'
    assert iDict['mintpy.load.azAngleFile'] == 'auto'
    assert iDict['mintpy.load.shadowMaskFile'] == 'auto'
    assert iDict['mintpy.load.incAngleFile'] == str(out_dir / 'incidenceAngle.tif')
    assert 'was not refreshed by prep_isce3' in out
    assert 'mintpy.load.demFile = auto' in out


def test_empty_obs_warns_and_still_prepares_geometry(tmp_path, monkeypatch, capsys):
    """After slc2ifg/work is deleted, warn that geometry will be full-res/1x1."""
    geom_src = _geom_src(tmp_path)
    out_dir = geom_src.parent / 'merged_geom'
    calls = []

    def writer(iargs, d):
        calls.append(iargs)
        _write_merged(d, MERGED_FILES.values())

    _install_fake_prep(monkeypatch, writer)
    missing_unw = str(tmp_path / 'missing' / '*.unw.tif')
    iDict = _idict(geom_src, **{'mintpy.load.unwFile': missing_unw})

    load_data.prepare_metadata(iDict)
    out = capsys.readouterr().out

    assert 'WARNING: no observation files matched mintpy.load.unwFile/' in out
    assert 'full resolution (ALOOKS=RLOOKS=1)' in out
    assert 'Run slc2ifg first' in out
    assert missing_unw in out
    # prep still ran (no -f), then geometry was auto-wired
    assert len(calls) == 1
    assert '-f' not in calls[0]
    assert iDict['mintpy.load.demFile'] == str(out_dir / 'height.tif')


def test_auto_wire_not_applied_when_prep_fails(tmp_path, monkeypatch, capsys):
    geom_src = _geom_src(tmp_path)

    def failing_prep(iargs, out_dir):
        raise RuntimeError('boom')

    _install_fake_prep(monkeypatch, failing_prep)
    iDict = _idict(geom_src)

    with pytest.warns(UserWarning, match='prep_isce3.py failed'):
        load_data.prepare_metadata(iDict)

    for key in AUTO_GEOM_KEYS:
        assert iDict[key] == 'auto', key
    assert 'mintpy.load.demFile = ' not in capsys.readouterr().out


#########################################################################
# end-to-end synthetic: real prep_isce3 + read_inps + geometry HDF5 write
#########################################################################
EPSG = 32605
ROWS, COLS = 20, 20
X0, Y0 = 500000.0, 4000000.0


def _write_static_layers_h5(path, rows=ROWS, cols=COLS):
    import h5py

    x_coords = X0 + 10.0 * np.arange(cols)
    y_coords = Y0 - 10.0 * np.arange(rows)        # descending (north-up)
    with h5py.File(path, 'w') as f:
        grp = f.create_group('data')
        grp.create_dataset('x_coordinates', data=x_coords, dtype=np.float64)
        grp.create_dataset('y_coordinates', data=y_coords, dtype=np.float64)
        proj = grp.create_dataset('projection', data=np.int32(0))
        proj.attrs['epsg_code'] = np.int64(EPSG)
        grp.create_dataset('z', data=np.full((rows, cols), 100.0, dtype=np.float32))
        grp.create_dataset('los_east', data=np.full((rows, cols), -0.1, dtype=np.float32))
        grp.create_dataset('los_north', data=np.full((rows, cols), 0.2, dtype=np.float32))
        grp.create_dataset('layover_shadow_mask',
                           data=np.zeros((rows, cols), dtype=np.int8))
        grp.create_dataset('local_incidence_angle',
                           data=np.full((rows, cols), 35.0, dtype=np.float32))
        # minimal burst metadata so prep_isce3 can generate a complete burst XML
        # (empty startUTC/stopUTC would yield an unparsable .rsc sidecar)
        meta = f.create_group('metadata/processing_information/input_burst_metadata')
        meta.create_dataset('sensing_start', data='2021-01-04 04:30:18.346686')
        meta.create_dataset('sensing_stop', data='2021-01-04 04:30:21.430020')
        meta.create_dataset('prf_raw_data', data=1451.627)
        meta.create_dataset('wavelength', data=0.05546576)
        meta.create_dataset('starting_range', data=845516.0)
        meta.create_dataset('range_pixel_spacing', data=2.33)
        meta.create_dataset('azimuth_time_interval', data=0.0020555)
        meta.create_dataset('orbit_direction', data='ascending')
        meta.create_dataset('polarization', data='VV')
        meta.create_dataset('track_number', data=124)
        meta.create_dataset('absolute_orbit_number', data=25000)
        meta.create_dataset('burst_id', data='t124_264305_iw2')
    return str(path)


def _write_unw_tif(path):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    ds = gdal.GetDriverByName('GTiff').Create(str(path), 10, 10, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((500000.0, 20.0, 0.0, 4000000.0, 0.0, -20.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(EPSG)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(np.zeros((10, 10), dtype=np.float32))
    ds = None
    return str(path)


def test_load_data_isce3_auto_discovers_merged_geometry(tmp_path, capsys):
    geom_src = _geom_src(tmp_path)
    _write_static_layers_h5(geom_src / 'static_layers_t124_264305_iw2.h5')
    unw = _write_unw_tif(tmp_path / 'ifgrams' / '20210104_20210110.unw.tif')

    iDict = _idict(geom_src, **{'mintpy.load.unwFile': unw})
    load_data.prepare_metadata(iDict)
    prep_out = capsys.readouterr().out
    assert 'WARNING: reference interferogram has a south-up' not in prep_out
    assert 'WARNING: no reference interferogram found' not in prep_out

    out_dir = geom_src.parent / 'merged_geom'
    for key, fname in MERGED_FILES.items():
        assert os.path.isfile(out_dir / fname)
        assert iDict[key] == str(out_dir / fname)

    geom_dset_name2template_key = {
        **load_data.GEOM_DSET_NAME2TEMPLATE_KEY,
        **load_data.IFG_DSET_NAME2TEMPLATE_KEY,
        **load_data.OFF_DSET_NAME2TEMPLATE_KEY,
    }
    geom_geo_obj, geom_radar_obj = load_data.read_inps_dict2geometry_dict_object(
        iDict, geom_dset_name2template_key)
    out = capsys.readouterr().out
    assert 'searching geometry files info' in out
    assert f'height          : {out_dir / "height.tif"}' in out
    assert 'WARNING: No reqired height data files found!' not in out
    assert geom_geo_obj is not None and geom_radar_obj is None

    out_file = tmp_path / 'inputs' / 'geometryGeo.h5'
    geom_geo_obj.write2hdf5(outputFile=str(out_file), access_mode='w',
                            box=None, xstep=1, ystep=1, compression='lzf')
    assert out_file.is_file()

    data, atr = readfile.read(str(out_file), datasetName='height')
    assert data.shape == (10, 10)
    assert np.all(np.isfinite(data))
    assert float(atr['Y_STEP']) == pytest.approx(-20.0)
    import h5py
    with h5py.File(out_file, 'r') as h5:
        datasets = set(h5.keys())
    for ds_name in ('height', 'incidenceAngle', 'azimuthAngle', 'shadowMask'):
        assert ds_name in datasets, ds_name
