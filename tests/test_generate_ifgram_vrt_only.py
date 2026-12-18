#!/usr/bin/env python3
"""Tests for the in-memory full-resolution path (lazy VRT, no fullres .int.tif).

The single-burst engine chain must read the SLCs by window and compute the
full-resolution interferogram on the fly through a lazy GDAL VRT
(``fullres.int.vrt``, ``SrcRect``/``DstRect`` windowed to ``slc2ifg.bbox``), so:

  * no ``work/cropped_slc`` tree and no ``fullres.int.tif`` are written;
  * ``multilook`` reads the VRT via GDAL and writes ``mli.int.tif``;
  * downstream stages keep consuming mli/filt as before;
  * multi-burst runs still stitch the per-burst lazy VRTs into a materialised
    stitched ``fullres.int.tif``;
  * ``crop_slc`` remains an explicit opt-in stage (never implied by a bbox).
"""

import json
import os
import sys
import time
from pathlib import Path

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
h5py = pytest.importorskip('h5py')

from mintpy.stdproc import io as sio  # noqa: E402
from mintpy.stdproc.engine.config import load_engine_config  # noqa: E402
from mintpy.stdproc.engine.engine import Engine  # noqa: E402
from mintpy.stdproc.engine.manifest import (  # noqa: E402
    Manifest,
    execute_cleanup,
    plan_cleanup,
)
from mintpy.stdproc.engine.tool import ToolContext  # noqa: E402
from mintpy.stdproc.engine.tools.generate_ifgram import (  # noqa: E402
    GenerateIfgramTool,
)
from mintpy.stdproc.generate_ifgram import process_single_pair  # noqa: E402
from mintpy.stdproc.multilook import multilook_data, multilook_tif  # noqa: E402
from mintpy.stdproc.utils import naming  # noqa: E402
from mintpy.stdproc.utils.vrt_utils import (  # noqa: E402
    VRTInterferogram,
    vrt_matches_window,
    window_geotransform,
)


# ------------------------------------------------------------------------
# Synthetic inputs
# ------------------------------------------------------------------------
def _write_cf_h5(path, data, x0=82.60, y0=17.90, dx=0.01, dy=-0.01):
    """Write an OPERA-style CF HDF5 SLC (x/y coordinates + grid_mapping)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = data.shape
    x_coords = np.array([x0 + dx * i for i in range(cols)])
    y_coords = np.array([y0 + dy * i for i in range(rows)])
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    with h5py.File(path, 'w') as f:
        x = f.create_dataset('/data/x_coordinates', data=x_coords)
        x.attrs['standard_name'] = 'projection_x_coordinate'
        x.attrs['units'] = 'degrees_east'
        y = f.create_dataset('/data/y_coordinates', data=y_coords)
        y.attrs['standard_name'] = 'projection_y_coordinate'
        y.attrs['units'] = 'degrees_north'
        vv = f.create_dataset('/data/VV', data=data.astype(np.complex64),
                              dtype=np.complex64)
        vv.attrs['grid_mapping'] = 'projection'
        vv.dims[0].attach_scale(y)
        vv.dims[1].attach_scale(x)
        proj = f.create_dataset('/data/projection', data=np.int32(0))
        proj.attrs['grid_mapping_name'] = np.bytes_(b'latitude_longitude')
        proj.attrs['epsg_code'] = np.int64(4326)
        proj.attrs['spatial_ref'] = np.bytes_(srs.ExportToWkt().encode())
    return path


def _write_slc_tif(path, arr, gt=(100.0, 0.01, 0.0, 10.0, 0.0, -0.01)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = gdal.GetDriverByName('GTiff').Create(
        str(path), arr.shape[1], arr.shape[0], 1, gdal.GDT_CFloat32)
    ds.SetGeoTransform(gt)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(np.asarray(arr, dtype=np.complex64))
    ds = None
    return path


def _open_vrt(path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    try:
        return {
            'size': (ds.RasterXSize, ds.RasterYSize),
            'gt': ds.GetGeoTransform(can_return_null=True),
            'proj': ds.GetProjection(),
            'data': ds.GetRasterBand(1).ReadAsArray(),
        }
    finally:
        ds = None


def _source_gt(path):
    ds = gdal.Open(sio.hdf5_gdal_source(path, None, probe=True),
                   gdal.GA_ReadOnly)
    try:
        return ds.GetGeoTransform(can_return_null=True)
    finally:
        ds = None


def _random_pair(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.normal(size=(rows, cols))
         + 1j * rng.normal(size=(rows, cols))).astype(np.complex64)
    b = (rng.normal(size=(rows, cols))
         + 1j * rng.normal(size=(rows, cols))).astype(np.complex64)
    return a, b


def _smooth_pair(rows, cols):
    """Spatially coherent SLCs so SNAPHU unwraps the tiny test scene cleanly."""
    yy, xx = np.mgrid[0:rows, 0:cols]
    phase = 0.02 * xx + 0.01 * yy
    amp = 1.0 + 0.2 * np.sin(0.1 * xx) + 0.2 * np.cos(0.08 * yy)
    a = (amp * np.exp(1j * phase)).astype(np.complex64)
    b = (amp * np.exp(1j * (phase + 0.001 * xx))).astype(np.complex64)
    return a, b


def _write_cfg(root, slc_input, extra):
    cfg = root / 'mini.cfg'
    cfg.write_text(
        f'slc2ifg.work_dir = {root / "work"}\n'
        f'slc2ifg.slc_input = {slc_input}\n'
        'slc2ifg.processor = isce3\n'
        'engine.max_workers = 2\n'
        'engine.gpu = false\n'
        'engine.keep_intermediates = all\n'
        + extra)
    return cfg


def _gen_ctx(slc_dir, pair_dir, d1, d2, bbox, *, no_skip=False):
    vrt_path = pair_dir / 'fullres.int.vrt'
    return ToolContext(
        tool_name='generate_ifgram',
        inputs={'pairs_file': None, 'slc_dir': [slc_dir],
                'date1': d1, 'date2': d2, 'burst': None},
        outputs={'ifg': vrt_path, 'pair_dir': pair_dir},
        params={'processor': 'isce3', 'max_workers': 1,
                'only_vrt': False, 'bbox': bbox, 'bbox_buffer': 0.0,
                'no_skip_existing': no_skip},
        work_dir=pair_dir.parent,
    )


# ------------------------------------------------------------------------
# 1. Windowed lazy VRT over source SLCs
# ------------------------------------------------------------------------
def test_windowed_vrt_over_hdf5_reads_only_the_bbox(tmp_path):
    """A windowed VRT over CF HDF5 sources has the window extent/GT and values."""
    rows, cols = 40, 60
    a, b = _random_pair(rows, cols, seed=1)
    ref = _write_cf_h5(tmp_path / '20220105.slc.h5', a)
    sec = _write_cf_h5(tmp_path / '20220117.slc.h5', b)

    bbox = (82.67, 17.58, 82.77, 17.68)
    win = sio.bbox_to_window(str(ref), bbox, None, 0.0)
    assert win is not None
    x0, y0, w, h = win
    assert 0 < w < cols and 0 < h < rows
    assert x0 > 0 and y0 > 0          # a real interior sub-window

    vrt = tmp_path / 'fullres.int.vrt'
    VRTInterferogram(ref, sec, vrt, window=win)

    text = vrt.read_text()
    assert '<SrcRect' in text and '<DstRect' in text
    assert f'xOff="{x0}" yOff="{y0}" xSize="{w}" ySize="{h}"' in text

    got = _open_vrt(vrt)
    assert got['size'] == (w, h)
    src_gt = _source_gt(ref)
    assert got['gt'] == pytest.approx(window_geotransform(src_gt, x0, y0))
    assert got['proj']
    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
    np.testing.assert_allclose(got['data'], exp, rtol=1e-5, atol=1e-5)

    # matches the expected window; a stale full/extent or shifted window does not
    assert vrt_matches_window(vrt, ref, win)
    assert not vrt_matches_window(vrt, ref, (0, 0, cols - 1, rows))
    shift = (x0 + 1, y0, w, h) if x0 + 1 + w <= cols else (x0, y0 + 1, w, h)
    assert not vrt_matches_window(vrt, ref, shift)

    # an out-of-bounds window is rejected
    with pytest.raises(ValueError):
        VRTInterferogram(ref, sec, tmp_path / 'bad.int.vrt',
                         window=(cols - 2, 0, 5, 5))


def test_multilook_reads_the_lazy_vrt_directly(tmp_path):
    """multilook_tif consumes the windowed VRT via GDAL and writes mli.int.tif."""
    rows, cols = 40, 60
    a, b = _random_pair(rows, cols, seed=2)
    ref = _write_cf_h5(tmp_path / '20220105.slc.h5', a)
    sec = _write_cf_h5(tmp_path / '20220117.slc.h5', b)
    win = sio.bbox_to_window(str(ref), (82.67, 17.58, 82.77, 17.68), None, 0.0)
    x0, y0, w, h = win

    vrt = tmp_path / '20220105_20220117' / 'fullres.int.vrt'
    VRTInterferogram(ref, sec, vrt, window=win)
    mli = tmp_path / '20220105_20220117' / 'mli.int.tif'
    multilook_tif(str(vrt), str(mli), lks_y=2, lks_x=2, processor='isce3')

    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
    exp_mli = multilook_data(exp, 2, 2, 'mean')
    ds = gdal.Open(str(mli), gdal.GA_ReadOnly)
    try:
        assert (ds.RasterXSize, ds.RasterYSize) == (w // 2, h // 2)
        np.testing.assert_allclose(ds.GetRasterBand(1).ReadAsArray(), exp_mli,
                                   rtol=1e-5, atol=1e-5)
        got_gt = ds.GetGeoTransform(can_return_null=True)
    finally:
        ds = None
    src_gt = _source_gt(ref)
    vrt_gt = window_geotransform(src_gt, x0, y0)
    assert got_gt == pytest.approx((vrt_gt[0], vrt_gt[1] * 2, 0.0,
                                    vrt_gt[3], 0.0, vrt_gt[5] * 2))


# ------------------------------------------------------------------------
# 2. generate_ifgram: VRT target vs legacy materialised target
# ------------------------------------------------------------------------
def test_process_single_pair_vrt_target_skips_materialisation(tmp_path):
    """A ``.vrt`` target is windowed and becomes the product; no TIF is written."""
    rows, cols = 20, 24
    a, b = _random_pair(rows, cols, seed=3)
    gt = (100.0, 0.01, 0.0, 10.0, 0.0, -0.01)
    p1 = _write_slc_tif(tmp_path / '20220105.slc.tif', a, gt)
    p2 = _write_slc_tif(tmp_path / '20220117.slc.tif', b, gt)
    win = (5, 3, 10, 8)

    pair_dir = tmp_path / 'vrt_case'
    vrt = pair_dir / 'fullres.int.vrt'
    pair_info = ('20220105-20220117', '20220105', '20220117', p1, p2,
                 vrt, vrt, True, None, 'isce3', False, win)
    date12, ok, msg = process_single_pair(pair_info)
    assert date12 == '20220105-20220117'
    assert ok and 'VRT created' in msg
    assert vrt.is_file()
    assert not (pair_dir / 'fullres.int.tif').exists()

    got = _open_vrt(vrt)
    assert got['size'] == (win[2], win[3])
    x0, y0, w, h = win
    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
    np.testing.assert_allclose(got['data'], exp, rtol=1e-5, atol=1e-5)
    assert got['gt'] == pytest.approx(window_geotransform(gt, x0, y0))


def test_process_single_pair_tif_target_still_materialises(tmp_path):
    """A raster target keeps the legacy full-VRT + windowed-materialisation path."""
    rows, cols = 20, 24
    a, b = _random_pair(rows, cols, seed=4)
    gt = (100.0, 0.01, 0.0, 10.0, 0.0, -0.01)
    p1 = _write_slc_tif(tmp_path / '20220105.slc.tif', a, gt)
    p2 = _write_slc_tif(tmp_path / '20220117.slc.tif', b, gt)
    win = (5, 3, 10, 8)

    pair_dir = tmp_path / 'tif_case'
    vrt = pair_dir / 'fullres.int.vrt'
    tif = pair_dir / 'fullres.int.tif'
    pair_info = ('20220105-20220117', '20220105', '20220117', p1, p2,
                 vrt, tif, True, None, 'isce3', False, win)
    date12, ok, msg = process_single_pair(pair_info)
    assert date12 == '20220105-20220117' and ok
    assert 'Created interferogram' in msg
    assert _open_vrt(vrt)['size'] == (cols, rows)   # full-extent VRT
    ds = gdal.Open(str(tif), gdal.GA_ReadOnly)
    try:
        assert (ds.RasterXSize, ds.RasterYSize) == (win[2], win[3])
        x0, y0, w, h = win
        exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
        np.testing.assert_allclose(ds.GetRasterBand(1).ReadAsArray(), exp,
                                   rtol=1e-5, atol=1e-5)
        assert ds.GetGeoTransform() == pytest.approx(
            window_geotransform(gt, x0, y0))
    finally:
        ds = None


def test_process_single_pair_only_vrt_still_supported(tmp_path):
    """only_vrt on a raster target creates the VRT but no materialised file."""
    rows, cols = 16, 16
    a, b = _random_pair(rows, cols, seed=5)
    gt = (100.0, 0.01, 0.0, 10.0, 0.0, -0.01)
    p1 = _write_slc_tif(tmp_path / '20220105.slc.tif', a, gt)
    p2 = _write_slc_tif(tmp_path / '20220117.slc.tif', b, gt)
    pair_dir = tmp_path / 'only_vrt_case'
    vrt = pair_dir / 'fullres.int.vrt'
    tif = pair_dir / 'fullres.int.tif'
    pair_info = ('20220105-20220117', '20220105', '20220117', p1, p2,
                 vrt, tif, True, None, 'isce3', True, None)
    date12, ok, msg = process_single_pair(pair_info)
    assert date12 == '20220105-20220117' and ok
    assert 'VRT created' in msg
    assert vrt.is_file() and not tif.exists()


# ------------------------------------------------------------------------
# 3. Engine single-burst chain (bbox, no crop_slc): full acceptance chain
# ------------------------------------------------------------------------
def test_engine_single_burst_bbox_chain_writes_vrt_not_fullres_tif(tmp_path):
    """Acceptance: bbox chain writes no cropped_slc / fullres.int.tif; multilook
    reads the windowed VRT and downstream stages consume mli/filt as before."""
    rows, cols = 100, 100
    a, b = _smooth_pair(rows, cols)
    burst = tmp_path / 't019_039635_iw2'
    ref = _write_cf_h5(burst / '20220105.slc.h5', a)
    _write_cf_h5(burst / '20220117.slc.h5', b)
    bbox = (82.62, 17.52, 82.82, 17.72)

    cfg = _write_cfg(
        tmp_path, burst,
        f'slc2ifg.bbox = {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n'
        'engine.stages = ifgram_list,generate_ifgram,multilook,filter,'
        'phsig_coh,unwrap\n'
        'slc2ifg.multilook.lks_y = 2\n'
        'slc2ifg.multilook.lks_x = 2\n'
        'slc2ifg.filter.goldstein.psize = 8\n'
        'slc2ifg.filter.goldstein.alpha = 0.5\n'
        'slc2ifg.generate_coh.ps_window_size = 3\n'
        'slc2ifg.generate_coh.ps_gradient_window = 3\n'
        'slc2ifg.unwrap.snaphu.min_region_size = 10\n')
    eng = Engine(load_engine_config(str(cfg)))

    graph = eng.plan(dry_run=True)
    dp = '20220105_20220117'
    ifgram_dir = tmp_path / 'work' / 'ifgrams'
    vrt_path = naming.ifg_vrt_path(ifgram_dir, '20220105', '20220117')
    assert 'cropped_slc' not in graph.nodes
    gen = graph.nodes[f'generate_ifgram#single#{dp}']
    assert Path(gen.ctx.outputs['ifg']) == vrt_path
    assert Path(graph.nodes[f'multilook#{dp}'].ctx.inputs['ifg']) == vrt_path

    assert eng.run() is True

    work = tmp_path / 'work'
    assert not (work / 'cropped_slc').exists()
    assert list(work.rglob('fullres.int.tif')) == []
    assert vrt_path.is_file()

    win = sio.bbox_to_window(str(ref), bbox, None, 0.0)
    x0, y0, w, h = win
    got = _open_vrt(vrt_path)
    assert got['size'] == (w, h)
    src_gt = _source_gt(ref)
    exp_gt = window_geotransform(src_gt, x0, y0)
    assert got['gt'] == pytest.approx(exp_gt)
    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
    np.testing.assert_allclose(got['data'], exp, rtol=1e-5, atol=1e-5)

    # multilook read the VRT via GDAL and wrote mli.int.tif
    mli_path = naming.ifg_path(ifgram_dir, '20220105', '20220117', 'mli')
    ds = gdal.Open(str(mli_path), gdal.GA_ReadOnly)
    try:
        assert (ds.RasterXSize, ds.RasterYSize) == (w // 2, h // 2)
        np.testing.assert_allclose(
            ds.GetRasterBand(1).ReadAsArray(),
            multilook_data(exp, 2, 2, 'mean'), rtol=1e-5, atol=1e-5)
        assert ds.GetGeoTransform() == pytest.approx(
            (exp_gt[0], exp_gt[1] * 2, 0.0, exp_gt[3], 0.0, exp_gt[5] * 2))
    finally:
        ds = None

    # downstream stages consume mli/filt as before
    filt = naming.ifg_path(ifgram_dir, '20220105', '20220117', 'filt_mli')
    phsig = naming.coh_path(ifgram_dir, '20220105', '20220117', 'filt_mli',
                            'phsig')
    unw = naming.unw_path(ifgram_dir, '20220105', '20220117', 'filt_mli')
    conn = naming.conncomp_path(ifgram_dir, '20220105', '20220117',
                                'filt_mli')
    for p in (filt, phsig, unw, conn):
        assert p.is_file(), p.name
    ds = gdal.Open(str(unw), gdal.GA_ReadOnly)
    try:
        assert (ds.RasterXSize, ds.RasterYSize) == (w // 2, h // 2)
        unw_data = ds.GetRasterBand(1).ReadAsArray()
        assert np.isfinite(unw_data).all()
    finally:
        ds = None

    # the manifest records the lazy VRT as the generate_ifgram product
    manifest = json.loads((work / 'engine' / 'manifest.json').read_text())
    entry = manifest['files'][str(vrt_path.resolve())]
    assert entry['node'] == f'generate_ifgram#single#{dp}'


# ------------------------------------------------------------------------
# 4. Multi-burst: per-burst lazy VRTs are stitched into a materialised TIF
# ------------------------------------------------------------------------
def test_engine_multi_burst_stitches_lazy_vrts(tmp_path):
    """Multi-burst/stitch is preserved: stitch reads the per-burst VRTs."""
    rows, cols = 40, 30
    slc_root = tmp_path / 'slcs'
    slcs = {}
    for ib, (b, x0) in enumerate((('t001_111111_iw1', 82.60),
                                  ('t002_222222_iw1', 82.70))):
        for idate, d in enumerate(('20220105', '20220117')):
            arr = _random_pair(rows, cols, seed=10 * ib + idate)[0]
            slcs[(b, d)] = _write_cf_h5(slc_root / b / f'{d}.slc.h5',
                                        arr, x0=x0, y0=17.80)
    bbox = (82.65, 17.45, 82.95, 17.75)
    cfg = _write_cfg(
        tmp_path, f'{slc_root}/t*',
        f'slc2ifg.bbox = {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n'
        'engine.stages = ifgram_list,generate_ifgram,stitch,multilook,filter\n'
        'slc2ifg.multilook.lks_y = 2\n'
        'slc2ifg.multilook.lks_x = 2\n'
        'slc2ifg.filter.goldstein.psize = 8\n')
    eng = Engine(load_engine_config(str(cfg)))
    graph = eng.plan(dry_run=True)

    dp = '20220105_20220117'
    ifgram_dir = tmp_path / 'work' / 'ifgrams'
    burst_keys = ['t001_111111_iw1', 't002_222222_iw1']
    vrt_paths = [naming.ifg_vrt_path(ifgram_dir / b, '20220105', '20220117')
                 for b in burst_keys]
    stitched = tmp_path / 'work' / 'stitched' / dp / 'fullres.int.tif'
    stitch = graph.nodes[f'stitch#{dp}#int_tif']
    assert [Path(p) for p in stitch.ctx.inputs['file_list']] == vrt_paths
    assert Path(stitch.ctx.outputs['stitched']) == stitched
    assert Path(graph.nodes[f'multilook#{dp}'].ctx.inputs['ifg']) == stitched
    assert graph.nodes[f'multilook#{dp}'].deps == [f'stitch#{dp}#int_tif']

    assert eng.run() is True

    work = tmp_path / 'work'
    assert not (work / 'cropped_slc').exists()
    for b, vrt in zip(burst_keys, vrt_paths):
        assert vrt.is_file(), b
        win = sio.bbox_to_window(str(slcs[(b, '20220105')]), bbox, None, 0.0)
        assert _open_vrt(vrt)['size'] == (win[2], win[3])
    # no per-burst fullres.int.tif; only the stitched one is materialised
    per_burst_tifs = [p for p in ifgram_dir.rglob('fullres.int.tif')]
    assert per_burst_tifs == []
    assert stitched.is_file()
    ds = gdal.Open(str(stitched), gdal.GA_ReadOnly)
    try:
        assert ds.RasterXSize > 0 and ds.RasterYSize > 0
        assert ds.GetGeoTransform(can_return_null=True)[5] < 0  # north-up
    finally:
        ds = None
    assert naming.ifg_path(ifgram_dir, '20220105', '20220117', 'mli').is_file()
    assert naming.ifg_path(ifgram_dir, '20220105', '20220117',
                           'filt_mli').is_file()


# ------------------------------------------------------------------------
# 4b. No-multilook chains read the lazy VRT directly (filter/phsig)
# ------------------------------------------------------------------------
def test_engine_without_multilook_reads_vrt_directly(tmp_path):
    """filter/phsig_coh consume the lazy VRT when multilook is not in the chain."""
    rows, cols = 48, 48
    a, b = _random_pair(rows, cols, seed=9)
    burst = tmp_path / 't019_039635_iw2'
    _write_cf_h5(burst / '20220105.slc.h5', a)
    _write_cf_h5(burst / '20220117.slc.h5', b)
    cfg = _write_cfg(
        tmp_path, burst,
        'slc2ifg.bbox = 82.63 17.58 82.77 17.68\n'
        'engine.stages = ifgram_list,generate_ifgram,filter,phsig_coh\n'
        'slc2ifg.filter.goldstein.psize = 8\n'
        'slc2ifg.generate_coh.ps_window_size = 3\n'
        'slc2ifg.generate_coh.ps_gradient_window = 3\n')
    eng = Engine(load_engine_config(str(cfg)))
    graph = eng.plan(dry_run=True)
    dp = '20220105_20220117'
    ifgram_dir = tmp_path / 'work' / 'ifgrams'
    vrt = naming.ifg_vrt_path(ifgram_dir, '20220105', '20220117')
    filt = naming.ifg_path(ifgram_dir, '20220105', '20220117', 'filt')
    phsig = naming.coh_path(ifgram_dir, '20220105', '20220117', 'filt',
                            'phsig')
    assert Path(graph.nodes[f'filter#{dp}'].ctx.inputs['ifg']) == vrt
    assert Path(graph.nodes[f'phsig_coh#{dp}'].ctx.inputs['ifg']) == filt

    assert eng.run() is True

    assert list((tmp_path / 'work').rglob('fullres.int.tif')) == []
    assert vrt.is_file() and filt.is_file() and phsig.is_file()


# ------------------------------------------------------------------------
# 5. BasicExecutor parity (slc2ifg.engine=none / no dask): same VRT-only path
# ------------------------------------------------------------------------
def test_basic_executor_uses_lazy_vrt_fullres(tmp_path):
    """BasicExecutor writes the lazy windowed VRT and reads it downstream."""
    from mintpy.stdproc.executor import BasicExecutor

    rows, cols = 100, 100
    a, b = _smooth_pair(rows, cols)
    work = tmp_path / 'work'
    burst = tmp_path / 't019_039635_iw2'
    ref = _write_cf_h5(burst / '20220105.slc.h5', a)
    _write_cf_h5(burst / '20220117.slc.h5', b)
    bbox = (82.62, 17.52, 82.82, 17.72)
    cfg = {
        'slc2ifg.work_dir': str(work),
        'slc2ifg.slc_input': str(burst),
        'slc2ifg.processor': 'isce3',
        'slc2ifg.bbox': f'{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}',
        'engine.stages': 'ifgram_list,generate_ifgram,multilook,filter,'
                         'phsig_coh,unwrap',
        'mintpy.compute.numWorker': '2',
        'slc2ifg.multilook.lks_y': '2',
        'slc2ifg.multilook.lks_x': '2',
        'slc2ifg.filter.goldstein.psize': '8',
        'slc2ifg.filter.goldstein.alpha': '0.5',
        'slc2ifg.generate_coh.ps_window_size': '3',
        'slc2ifg.generate_coh.ps_gradient_window': '3',
        'slc2ifg.unwrap.snaphu.min_region_size': '10',
    }
    BasicExecutor().run(cfg)

    ifgram_dir = work / 'ifgrams'
    dp = '20220105_20220117'
    vrt_path = naming.ifg_vrt_path(ifgram_dir, '20220105', '20220117')
    assert not (work / 'cropped_slc').exists()
    assert list(work.rglob('fullres.int.tif')) == []
    assert vrt_path.is_file()
    assert BasicExecutor._fullres_source(ifgram_dir, '20220105', '20220117',
                                         'isce3') == vrt_path

    win = sio.bbox_to_window(str(ref), bbox, None, 0.0)
    x0, y0, w, h = win
    got = _open_vrt(vrt_path)
    assert got['size'] == (w, h)
    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])
    np.testing.assert_allclose(got['data'], exp, rtol=1e-5, atol=1e-5)

    mli_path = naming.ifg_path(ifgram_dir, '20220105', '20220117', 'mli')
    ds = gdal.Open(str(mli_path), gdal.GA_ReadOnly)
    try:
        assert (ds.RasterXSize, ds.RasterYSize) == (w // 2, h // 2)
        np.testing.assert_allclose(
            ds.GetRasterBand(1).ReadAsArray(),
            multilook_data(exp, 2, 2, 'mean'), rtol=1e-5, atol=1e-5)
    finally:
        ds = None
    for name in ('filt_mli.int.tif', 'filt_mli.phsig.coh.tif',
                 'filt_mli.unw.tif'):
        assert (ifgram_dir / dp / name).is_file(), name


# ------------------------------------------------------------------------
# 6. crop_slc stays an explicit opt-in stage
# ------------------------------------------------------------------------
def test_crop_slc_is_explicit_opt_in(tmp_path):
    """Only listing crop_slc in engine.stages materialises cropped SLCs."""
    slcs = tmp_path / 'slcs'
    slcs.mkdir()
    for d in ('20220105', '20220117'):
        (slcs / f'{d}.slc.tif').touch()
    bbox = '1 2 3 4'

    # with crop_slc: crop node -> generate_ifgram consumes work/cropped_slc
    cfg_crop = _write_cfg(
        tmp_path, slcs,
        f'slc2ifg.bbox = {bbox}\n'
        'engine.stages = crop_slc,ifgram_list,generate_ifgram,multilook\n')
    g_crop = Engine(load_engine_config(str(cfg_crop))).plan(dry_run=True)
    dp = '20220105_20220117'
    assert 'crop_slc' in g_crop.nodes
    crop = g_crop.nodes['crop_slc']
    crop_dir = tmp_path / 'work' / 'cropped_slc'
    assert Path(crop.ctx.outputs['slc_dir']) == crop_dir
    gen = g_crop.nodes[f'generate_ifgram#single#{dp}']
    assert 'crop_slc' in gen.deps
    assert [Path(p) for p in gen.ctx.inputs['slc_dir']] == [crop_dir]
    assert 'bbox' not in gen.ctx.params
    assert 'bbox_buffer' not in gen.ctx.params
    assert Path(gen.ctx.outputs['ifg']).name == 'fullres.int.vrt'

    # without crop_slc: read-time crop straight from the source SLCs
    root2 = tmp_path / 'no_crop'
    slcs2 = root2 / 'slcs'
    slcs2.mkdir(parents=True)
    for d in ('20220105', '20220117'):
        (slcs2 / f'{d}.slc.tif').touch()
    cfg_nocrop = _write_cfg(
        root2, slcs2,
        f'slc2ifg.bbox = {bbox}\n'
        'engine.stages = ifgram_list,generate_ifgram,multilook\n')
    g_nocrop = Engine(load_engine_config(str(cfg_nocrop))).plan(dry_run=True)
    assert 'crop_slc' not in g_nocrop.nodes
    gen2 = g_nocrop.nodes[f'generate_ifgram#single#{dp}']
    assert gen2.deps == []
    assert [Path(p) for p in gen2.ctx.inputs['slc_dir']] == [slcs2]
    assert str(gen2.ctx.params['bbox']).strip() == bbox


# ------------------------------------------------------------------------
# 7. Stale VRT rebuild + resume skip + no_skip_existing
# ------------------------------------------------------------------------
def test_generate_ifgram_tool_stale_vrt_resume_and_recompute(tmp_path):
    """Stale full-extent VRT is rebuilt for a bbox; resume skips; no_skip redoes."""
    rows, cols = 40, 60
    a, b = _random_pair(rows, cols, seed=6)
    slcs = tmp_path / 'slcs'
    ref = _write_cf_h5(slcs / '20220105.slc.h5', a)
    sec = _write_cf_h5(slcs / '20220117.slc.h5', b)
    bbox = (82.67, 17.58, 82.77, 17.68)
    win = sio.bbox_to_window(str(ref), bbox, None, 0.0)
    x0, y0, w, h = win
    exp = a[y0:y0 + h, x0:x0 + w] * np.conj(b[y0:y0 + h, x0:x0 + w])

    pair_dir = tmp_path / 'work' / 'ifgrams' / '20220105_20220117'
    vrt_path = pair_dir / 'fullres.int.vrt'
    # stale full-extent VRT from an older run
    VRTInterferogram(ref, sec, vrt_path, window=None)
    assert _open_vrt(vrt_path)['size'] == (cols, rows)

    tool = GenerateIfgramTool()
    ctx = _gen_ctx(slcs, pair_dir, '20220105', '20220117',
                   f'{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}')
    out = tool.run(ctx)
    assert not ctx.skipped
    assert Path(out['ifg']) == vrt_path
    assert _open_vrt(vrt_path)['size'] == (w, h)
    np.testing.assert_allclose(_open_vrt(vrt_path)['data'], exp,
                               rtol=1e-5, atol=1e-5)

    # resume: ready outputs are skipped and not rewritten
    mtime = vrt_path.stat().st_mtime_ns
    ctx2 = _gen_ctx(slcs, pair_dir, '20220105', '20220117',
                    f'{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}')
    out2 = tool.run(ctx2)
    assert ctx2.skipped
    assert Path(out2['ifg']) == vrt_path
    assert vrt_path.stat().st_mtime_ns == mtime

    # no_skip_existing: existing VRT is removed and recomputed
    time.sleep(0.02)
    ctx3 = _gen_ctx(slcs, pair_dir, '20220105', '20220117',
                    f'{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}',
                    no_skip=True)
    tool.run(ctx3)
    assert not ctx3.skipped
    assert vrt_path.is_file()
    assert vrt_path.stat().st_mtime_ns > mtime
    assert _open_vrt(vrt_path)['size'] == (w, h)


# ------------------------------------------------------------------------
# 8. Manifest / cleanup with the lazy VRT
# ------------------------------------------------------------------------
def test_manifest_cleanup_handles_lazy_vrt(tmp_path):
    """The VRT is an intermediate of generate_ifgram; stage keeps protect it."""
    m = Manifest(tmp_path / 'manifest.json')
    dp = '20220105_20220117'
    pair_dir = tmp_path / 'ifgrams' / dp
    pair_dir.mkdir(parents=True)
    vrt = pair_dir / 'fullres.int.vrt'
    vrt.write_text('<VRTDataset/>')
    mli = pair_dir / 'mli.int.tif'
    mli.write_text('x')
    filt = pair_dir / 'filt_mli.int.tif'
    filt.write_text('x')
    phsig = pair_dir / 'filt_mli.phsig.coh.tif'
    phsig.write_text('x')
    unw = pair_dir / 'filt_mli.unw.tif'
    unw.write_text('x')
    m.record(f'generate_ifgram#single#{dp}', [vrt, pair_dir])
    m.record(f'multilook#{dp}', [mli])
    m.record(f'filter#{dp}', [filt])
    m.record(f'phsig_coh#{dp}', [phsig])
    m.record(f'unwrap#{dp}', [unw])

    # default policy: intermediates (incl. the VRT) go, final products stay
    to_delete = plan_cleanup(m, keep_policy='none')
    assert vrt in to_delete and mli in to_delete and filt in to_delete
    assert unw not in to_delete
    assert pair_dir not in to_delete

    # India-like keep list: VRT is not listed, so it is still cleaned
    to_delete_india = plan_cleanup(m, keep_policy='multilook,filter,phsig_coh')
    assert to_delete_india == [vrt]

    # listing generate_ifgram keeps the lazy VRT
    to_delete_keep = plan_cleanup(
        m, keep_policy='generate_ifgram,multilook,filter,phsig_coh')
    assert vrt not in to_delete_keep
    assert to_delete_keep == []

    execute_cleanup(to_delete)
    assert not vrt.exists() and not mli.exists()
    assert unw.exists() and pair_dir.is_dir()


# ------------------------------------------------------------------------
# 9. Naming helpers
# ------------------------------------------------------------------------
def test_naming_vrt_path_and_variant(tmp_path):
    vrt = naming.ifg_vrt_path(tmp_path, '20220105', '20220117')
    assert vrt == tmp_path / '20220105_20220117' / 'fullres.int.vrt'
    assert naming.variant_of(vrt) == 'fullres'
    assert naming.variant_of(tmp_path / 'mli.int.vrt') == 'mli'
    assert naming.variant_of(tmp_path / 'filt_mli.int.vrt') == 'filt_mli'
    with pytest.raises(ValueError):
        naming.ifg_vrt_path(tmp_path, '20220105', '20220117', variant='bad')
