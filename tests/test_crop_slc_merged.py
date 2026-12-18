#!/usr/bin/env python3
"""Tests for the merged ``stdproc.crop_slc``.

Covers:
  * isce3: a geocoded GeoTIFF is cropped to the bbox window, keeping its
    (shifted) georeferencing and writing ``yyyymmdd.slc.tif``;
  * isce2: the radar window comes from the standard ``<merged>/geom_reference``
    ``lon.rdr.full`` / ``lat.rdr.full`` lookup tables, the SLC is written as a
    georeferenced-free GeoTIFF, and the geometry products are cropped in their
    original ENVI + ``.hdr`` / ``.xml`` form;
  * a bbox with no overlap is skipped rather than mis-written;
  * isce2 without the standard geometry tree is rejected;
  * ``dry_run`` writes nothing.
"""

import os
import sys

import numpy as np
import pytest

for _pj in (
    os.path.join(os.path.dirname(os.path.dirname(sys.executable)), 'share', 'proj'),
    os.path.join(os.environ.get('CONDA_PREFIX', ''), 'share', 'proj'),
):
    if os.path.isdir(_pj) and 'PROJ_LIB' not in os.environ:
        os.environ['PROJ_LIB'] = _pj
        break

gdal = pytest.importorskip('osgeo.gdal')
from osgeo import osr  # noqa: E402

gdal.UseExceptions()

from mintpy.stdproc import io as sio  # noqa: E402
from mintpy.stdproc.crop_slc import crop_slc  # noqa: E402
from mintpy.utils import readfile  # noqa: E402


def _write_tif(path, arr, gt=None, epsg=None):
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds = gdal.GetDriverByName('GTiff').Create(path, arr.shape[1], arr.shape[0], 1,
                                              gdal.GDT_CFloat32)
    if gt is not None:
        ds.SetGeoTransform(gt)
    if epsg:
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(epsg)
        ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(np.asarray(arr, dtype=np.complex64))
    ds = None
    return path


def test_crop_isce3_geocoded(tmp_path):
    slc_dir = tmp_path / 'slc'
    slc_dir.mkdir()
    arr = (np.arange(400).reshape(20, 20) + 1j).astype(np.complex64)
    _write_tif(slc_dir / '20200101.slc.tif', arr,
               gt=(-120.0, 0.01, 0.0, 40.0, 0.0, -0.01), epsg=4326)

    out_dir = tmp_path / 'cropped'
    ret = crop_slc(input_dir=str(slc_dir), output_dir=str(out_dir),
                   bbox=(-120.01, 39.79, -119.94, 40.01), processor='isce3',
                   pattern='*.slc.tif')
    assert ret == 0

    out = out_dir / '20200101.slc.tif'
    assert out.is_file()
    atr = readfile.read_attribute(out)
    assert atr['FILE_TYPE'] == '.slc'
    assert float(atr['X_FIRST']) == -120.0
    assert float(atr['X_STEP']) == 0.01
    assert str(atr['EPSG']) == '4326'

    data, _ = sio.read_raster(out)
    assert np.iscomplexobj(data)
    assert data.shape[0] == 20


def _make_radar_inputs(root):
    """Standard ISCE2 merged tree.

    ``<root>/merged/SLC/<date>/*.slc.full`` plus the geometry in
    ``<root>/merged/geom_reference`` (``lat.rdr.full`` / ``lon.rdr.full``),
    which ``crop_slc`` derives automatically from the SLC input.
    """
    merged = root / 'merged'
    geom = merged / 'geom_reference'
    geom.mkdir(parents=True)
    lat = (30.0 - np.arange(20)[:, None] * 0.001) + np.zeros((20, 20))
    lon = (100.0 + np.arange(20)[None, :] * 0.001) + np.zeros((20, 20))
    for name, arr in (('lat.rdr.full', lat), ('lon.rdr.full', lon)):
        ds = gdal.GetDriverByName('GTiff').Create(str(geom / name), 20, 20, 1,
                                                  gdal.GDT_Float32)
        ds.GetRasterBand(1).WriteArray(arr.astype(np.float32))
        ds = None

    slc_dir = merged / 'SLC'
    d = slc_dir / '20200102'
    d.mkdir(parents=True)
    arr = np.full((20, 20), 2j, dtype=np.complex64)
    _write_tif(d / '20200102.slc.full', arr)
    return merged, slc_dir


def test_crop_isce2_geoless_tif_and_envi_geometry(tmp_path):
    merged, slc_dir = _make_radar_inputs(tmp_path)

    out_dir = tmp_path / 'cropped'
    ret = crop_slc(input_dir=str(slc_dir / '*'), output_dir=str(out_dir),
                   bbox=(100.004, 29.990, 100.008, 29.996), processor='isce2',
                   pattern='*.slc.full')
    assert ret == 0

    # SLC -> georeferenced-free GeoTIFF
    out = out_dir / '20200102.slc.tif'
    assert out.is_file()
    atr = readfile.read_attribute(out)
    for key in ('X_FIRST', 'Y_FIRST', 'X_STEP', 'Y_STEP', 'EPSG'):
        assert key not in atr, f'{key} must not exist on a radar-coordinate product'
    assert atr['PROCESSOR'] == 'gdal'
    assert atr['SLC2IFG_PROCESSOR'] == 'isce2'
    assert atr['FILE_TYPE'] == '.slc'

    data, _ = sio.read_raster(out)
    assert np.iscomplexobj(data)
    assert np.allclose(data, 2j)

    # geometry -> still ENVI + .hdr / .xml, cropped next to the output dir
    out_geom = tmp_path / 'geom'
    assert (out_geom / 'lat.rdr.full').is_file()
    assert (out_geom / 'lat.rdr.full.hdr').is_file()
    assert (out_geom / 'lat.rdr.full.xml').is_file()


def test_bbox_to_window_isce2_radar(tmp_path):
    """A geoless isce2 SLC maps the bbox through <merged>/geom_reference."""
    merged, slc_dir = _make_radar_inputs(tmp_path)
    slc = slc_dir / '20200102' / '20200102.slc.full'
    # bbox over cols 3..5 / rows 4..6 -> 1-px margin -> (x0, y0, w, h)
    window = sio.bbox_to_window(slc, (100.003, 29.994, 100.005, 29.996))
    assert window == (2, 3, 5, 5)


def test_crop_isce2_out_of_bbox(tmp_path):
    merged, slc_dir = _make_radar_inputs(tmp_path)
    out_dir = tmp_path / 'cropped'
    with pytest.raises(ValueError):
        crop_slc(input_dir=str(slc_dir / '*'), output_dir=str(out_dir),
                 bbox=(10.0, 10.0, 10.1, 10.1), processor='isce2',
                 pattern='*.slc.full')


def test_crop_isce3_no_overlap_is_skipped(tmp_path):
    slc_dir = tmp_path / 'slc'
    slc_dir.mkdir()
    _write_tif(slc_dir / '20200101.slc.tif', np.ones((10, 10), dtype=np.complex64),
               gt=(-120.0, 0.01, 0.0, 40.0, 0.0, -0.01), epsg=4326)

    out_dir = tmp_path / 'cropped'
    ret = crop_slc(input_dir=str(slc_dir), output_dir=str(out_dir),
                   bbox=(10.0, 10.0, 10.1, 10.1), processor='isce3',
                   pattern='*.slc.tif')
    assert ret == 0
    assert not (out_dir / '20200101.slc.tif').exists()


def test_crop_requires_bbox(tmp_path):
    with pytest.raises(ValueError):
        crop_slc(input_dir=str(tmp_path), output_dir=str(tmp_path / 'o'),
                 bbox=None, processor='isce3')


def test_crop_isce2_without_geometry_errors(tmp_path):
    """isce2 radar crop needs the standard <merged>/geom_reference tree."""
    slc_dir = tmp_path / 'SLC'
    slc_dir.mkdir()
    with pytest.raises(ValueError):
        crop_slc(input_dir=str(slc_dir), output_dir=str(tmp_path / 'o'),
                 bbox=(1.0, 2.0, 3.0, 4.0), processor='isce2', pattern='*.slc')


def test_crop_dry_run_writes_nothing(tmp_path):
    slc_dir = tmp_path / 'slc'
    slc_dir.mkdir()
    _write_tif(slc_dir / '20200101.slc.tif', np.ones((10, 10), dtype=np.complex64),
               gt=(-120.0, 0.01, 0.0, 40.0, 0.0, -0.01), epsg=4326)
    out_dir = tmp_path / 'cropped'
    ret = crop_slc(input_dir=str(slc_dir), output_dir=str(out_dir),
                   bbox=(-120.01, 39.79, -119.94, 40.01), processor='isce3',
                   pattern='*.slc.tif', dry_run=True)
    assert ret == 0
    assert not (out_dir / '20200101.slc.tif').exists()


def _write_cf_h5(path, x_coords, y_coords, data, epsg):
    """OPERA-style CSLC-like HDF5 with CF x/y coordinates and a VV dataset."""
    import h5py
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        grp = f.create_group('data')
        grp.create_dataset('x_coordinates', data=np.asarray(x_coords, dtype=np.float64))
        grp.create_dataset('y_coordinates', data=np.asarray(y_coords, dtype=np.float64))
        proj = grp.create_dataset('projection', data=np.int32(0))
        proj.attrs['epsg_code'] = np.int64(epsg)
        grp.create_dataset('VV', data=np.asarray(data, dtype=np.complex64))
    return path


def _utm_bbox_lonlat(epsg, xmin, ymin, xmax, ymax, pad=0.002):
    """WSEN lon/lat bbox covering a UTM rectangle (with a small pad)."""
    src = osr.SpatialReference()
    src.ImportFromEPSG(int(epsg))
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(src, dst)
    pts = [transform.TransformPoint(x, y) for x, y in
           ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))]
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return (min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad)


def test_crop_geocoded_hdf5_descending_y_is_north_up(tmp_path):
    """Descending y_coordinates must produce a north-up raster (negative Y_STEP)."""
    from mintpy.stdproc.crop_slc import crop_geocoded

    rows, cols = 10, 12
    x_coords = -120.0 + 0.01 * np.arange(cols)
    y_coords = 40.0 - 0.01 * np.arange(rows)          # descending (north-up)
    data = (np.arange(rows * cols).reshape(rows, cols) + 1j).astype(np.complex64)
    src = _write_cf_h5(tmp_path / '20200101.h5', x_coords, y_coords, data, 4326)

    out = tmp_path / 'cropped.slc.tif'
    # rows 2..6, cols 3..8 -> 1-px margin -> rows 1..8, cols 2..10
    wsen = (-119.97, 39.94, -119.92, 39.98)
    assert crop_geocoded(src, out, wsen) is True

    ds = gdal.Open(str(out))
    gt = ds.GetGeoTransform()
    out_data = ds.GetRasterBand(1).ReadAsArray()
    ds = None

    # The CF/NETCDF source geotransform uses pixel corners; the cropped grid
    # must equal the source grid restricted to window rows 1..8 / cols 2..10.
    src_x_step = x_coords[1] - x_coords[0]
    src_y_step = y_coords[1] - y_coords[0]
    src_gt = (x_coords[0] - 0.5 * src_x_step, src_x_step, 0.0,
              y_coords[0] - 0.5 * src_y_step, 0.0, src_y_step)
    win_gt = (src_gt[0] + 2 * src_gt[1], src_gt[1], 0.0,
              src_gt[3] + 1 * src_gt[5], 0.0, src_gt[5])
    assert gt == pytest.approx(win_gt, abs=1e-9)
    assert gt == pytest.approx((-119.985, 0.01, 0.0, 39.995, 0.0, -0.01), abs=1e-9)
    assert out_data.shape == (7, 8)
    assert np.allclose(out_data, data[1:8, 2:10])
    # north-up: bottom edge is south of top edge
    assert gt[3] + gt[5] * out_data.shape[0] < gt[3]


def test_crop_geocoded_hdf5_ascending_y_keeps_south_up(tmp_path):
    """Ascending y_coordinates keep the legacy +Y_STEP (row order preserved)."""
    from mintpy.stdproc.crop_slc import crop_geocoded

    rows, cols = 10, 12
    epsg = 32605
    x_coords = 258530.0 + 5.0 * np.arange(cols)
    y_coords = 2149900.0 + 10.0 * np.arange(rows)     # ascending (south-up)
    data = (np.arange(rows * cols).reshape(rows, cols) + 1j).astype(np.complex64)
    src = _write_cf_h5(tmp_path / '20200102.h5', x_coords, y_coords, data, epsg)

    wsen = _utm_bbox_lonlat(epsg, x_coords[0], y_coords[0], x_coords[-1], y_coords[-1])
    out = tmp_path / 'cropped.slc.tif'
    assert crop_geocoded(src, out, wsen) is True

    ds = gdal.Open(str(out))
    gt = ds.GetGeoTransform()
    out_data = ds.GetRasterBand(1).ReadAsArray()
    ds = None

    # full-extent window: corner-based source GT (south-up for ascending y)
    src_x_step = x_coords[1] - x_coords[0]
    src_y_step = y_coords[1] - y_coords[0]
    src_gt = (x_coords[0] - 0.5 * src_x_step, src_x_step, 0.0,
              y_coords[0] - 0.5 * src_y_step, 0.0, src_y_step)
    assert gt == pytest.approx(src_gt, abs=1e-6)
    assert gt == pytest.approx((x_coords[0] - 2.5, 5.0, 0.0, y_coords[0] - 5.0, 0.0, 10.0), abs=1e-6)
    assert gt[5] > 0          # south-up preserved for ascending y
    assert out_data.shape == (rows, cols)
    assert np.allclose(out_data, data)
