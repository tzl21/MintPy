#!/usr/bin/env python3
"""Geometry merge geotransform-sign handling (ISCE3/Dolphin static layers).

Covers:
  * a normal north-up reference grid yields valid merged geometry;
  * a north-up product carrying a wrong-sign south-up (+Y_STEP) geotransform
    (as produced before the crop_slc Y_STEP fix) triggers the guarded north-up
    fallback, prints a WARNING and still yields valid merged geometry;
  * a genuinely south-up reference that overlaps the static layers is NOT
    flipped (the fallback only fires when the raw bounds miss the source).
"""
import os
import sys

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

from mintpy.utils import isce3_utils  # noqa: E402

EPSG = 32605
ROWS, COLS = 20, 20
DX, DY = 10.0, 10.0
X0, Y0 = 500000.0, 4000000.0
TARGET_ROWS, TARGET_COLS = 10, 10


def _write_static_layers_h5(path, rows=ROWS, cols=COLS, descending=True):
    """Synthetic static_layers HDF5 (north-up by default: y descends)."""
    import h5py

    x_coords = X0 + DX * np.arange(cols)
    if descending:
        y_coords = Y0 - DY * np.arange(rows)
    else:
        y_coords = (Y0 - DY * (rows - 1)) + DY * np.arange(rows)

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
    return str(path)


def _write_ref_tif(path, gt, shape=(TARGET_ROWS, TARGET_COLS)):
    ds = gdal.GetDriverByName('GTiff').Create(
        str(path), shape[1], shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(EPSG)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(np.ones(shape, dtype=np.float32))
    ds = None
    return str(path)


def _run_merge(tmp_path, ref_file, out_name):
    geom_dir = tmp_path / 'geom'
    burst = geom_dir / 't124_264305_iw2'
    burst.mkdir(parents=True, exist_ok=True)
    _write_static_layers_h5(burst / 'static_layers_t124_264305_iw2.h5')
    out_dir = tmp_path / out_name
    merged = isce3_utils.extract_merge_geometry(
        geom_dir=str(geom_dir),
        output_dir=str(out_dir),
        geom_types=isce3_utils.GEOMETRY_FILENAMES,
        ref_int_file=ref_file,
    )
    return merged


def _valid_ratio(path):
    ds = gdal.Open(str(path))
    arr = ds.GetRasterBand(1).ReadAsArray()
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    gt = ds.GetGeoTransform()
    ds = None
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        ratio = float(np.mean(arr != nodata))
    else:
        ratio = float(np.mean(np.isfinite(arr)))
    return ratio, gt, arr.shape


def _assert_merged_valid(merged):
    # all five requested geometry layers plus the derived angles are present
    assert set(merged) == {
        'height.tif', 'los_east.tif', 'los_north.tif',
        'layover_shadow_mask.tif', 'local_incidence_angle.tif',
        'incidenceAngle.tif', 'azimuthAngle.tif',
    }
    for gtype, path in merged.items():
        ratio, gt, shape = _valid_ratio(path)
        assert shape == (TARGET_ROWS, TARGET_COLS), gtype
        assert ratio > 0.99, f'{gtype}: valid ratio {ratio:.3f}'
        assert gt[5] == pytest.approx(-20.0), f'{gtype}: Y_STEP {gt[5]}'


def test_merge_geometry_north_up_target(tmp_path, capsys):
    ref = _write_ref_tif(tmp_path / 'ref_north_up.tif',
                         (500000.0, 20.0, 0.0, 4000000.0, 0.0, -20.0))
    merged = _run_merge(tmp_path, ref, 'merged_nu')
    out = capsys.readouterr().out

    assert 'WARNING: reference interferogram has a south-up' not in out
    _assert_merged_valid(merged)


def test_merge_geometry_south_up_wrong_sign_falls_back(tmp_path, capsys):
    # old-style product: north-up data tagged with +Y_STEP / origin at the top
    ref = _write_ref_tif(tmp_path / 'ref_wrong_sign.tif',
                         (500000.0, 20.0, 0.0, 4000000.0, 0.0, 20.0))
    merged = _run_merge(tmp_path, ref, 'merged_fallback')
    out = capsys.readouterr().out

    assert 'WARNING: reference interferogram has a south-up' in out
    assert 'Y_STEP=-20.0' in out
    _assert_merged_valid(merged)


def test_merge_geometry_genuine_south_up_is_not_flipped(tmp_path, capsys):
    # genuinely south-up target (origin at the bottom) that overlaps the source
    ref = _write_ref_tif(tmp_path / 'ref_south_up.tif',
                         (500000.0, 20.0, 0.0, 3999810.0, 0.0, 20.0))
    _run_merge(tmp_path, ref, 'merged_su')
    out = capsys.readouterr().out

    assert 'WARNING: reference interferogram has a south-up' not in out


def test_interval_overlap():
    assert isce3_utils._interval_overlap(0.0, 10.0, 10.0, 20.0) == 0.0
    assert isce3_utils._interval_overlap(10.0, 20.0, 0.0, 10.0) == 0.0
    assert isce3_utils._interval_overlap(5.0, 15.0, 0.0, 10.0) == 5.0
    # arguments may be reversed
    assert isce3_utils._interval_overlap(20.0, 10.0, 0.0, 10.0) == 0.0
