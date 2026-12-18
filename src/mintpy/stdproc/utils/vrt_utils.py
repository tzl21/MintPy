#!/usr/bin/env python3
"""Native VRT interferogram creation — replaces dolphin.interferogram.VRTInterferogram.

Uses GDAL's built-in ``VRTDerivedRasterBand`` with ``PixelFunctionType="cmul"``
to compute ``ref_slc * conj(sec_slc)`` on-the-fly.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from osgeo import gdal
import re

gdal.UseExceptions()

logger = logging.getLogger(__name__)

DEFAULT_SUFFIX = ".int.vrt"
DEFAULT_DATETIME_FORMAT = "%Y%m%d"

# VRT template matching dolphin's VRTDerivedRasterBand format.  ``window_block``
# carries the optional <SrcRect>/<DstRect> pair that crops the sources to a
# pixel window (read-time bbox crop): the VRT itself then has the window's
# extent, so the pixels outside it are never read.
_VRT_TEMPLATE = """\
<VRTDataset rasterXSize="{xsize}" rasterYSize="{ysize}">
{geo_block}    <VRTRasterBand dataType="CFloat32" band="1" subClass="VRTDerivedRasterBand">
        <PixelFunctionType>cmul</PixelFunctionType>
        <SimpleSource>
            <SourceFilename relativeToVRT="{rel}">{ref_slc}</SourceFilename>{window_block}
        </SimpleSource>
        <SimpleSource>
            <SourceFilename relativeToVRT="{rel}">{sec_slc}</SourceFilename>{window_block}
        </SimpleSource>
    </VRTRasterBand>
</VRTDataset>
"""


def _format_nc_filename(filepath: Union[str, Path], subdataset: Optional[str] = None):
    """Format a filepath for GDAL, handling HDF5/NetCDF subdatasets.

    When ``subdataset`` is not given, the polarization subdataset of an HDF5
    SLC is auto-detected (preferring VV).  Delegates to
    :func:`mintpy.stdproc.io.hdf5_gdal_source` so the VRT sources and the
    readers share the very same connection string (and georeferencing).
    """
    # The NETCDF driver is used because it understands the CF metadata
    # (x/y_coordinates + grid_mapping) and therefore keeps the real
    # geotransform / CRS of an OPERA-style CSLC; the HDF5 driver reports none.
    from mintpy.stdproc.io import hdf5_gdal_source
    return hdf5_gdal_source(filepath, subdataset, probe=True)


def _is_hdf5(path: str) -> bool:
    """Check if a file is HDF5/NetCDF."""
    low = path.lower()
    return low.endswith(('.h5', '.hdf5', '.nc', '.nc4'))


def _get_raster_xysize(path: str) -> tuple:
    """Get (xsize, ysize) of a raster."""
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open: {path}")
    xsize, ysize = ds.RasterXSize, ds.RasterYSize
    ds = None
    return xsize, ysize


def _get_geotransform(path: str):
    """Return ``(geotransform, projection)``; geotransform is None when the
    raster carries no georeferencing (radar-coordinate isce2 product)."""
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open: {path}")
    try:
        gt = ds.GetGeoTransform(can_return_null=True)
    except TypeError:
        gt = ds.GetGeoTransform()
    proj = ds.GetProjection() if gt is not None else ''
    ds = None
    if gt is None:
        return None, ''
    return tuple(gt), proj


def window_geotransform(gt, x0: int, y0: int):
    """Shift a geotransform to the origin of pixel window ``(x0, y0)``.

    The origin is the *corner* of the window's first pixel, so the same GDAL
    geotransform convention as the source raster is kept (an HDF5 source
    reports corner coordinates that differ from the ``x/y_coordinates`` cell
    centres by half a pixel — never mix the two).
    """
    if gt is None:
        return None
    return (
        gt[0] + x0 * gt[1] + y0 * gt[2],
        gt[1],
        gt[2],
        gt[3] + x0 * gt[4] + y0 * gt[5],
        gt[4],
        gt[5],
    )


def vrt_matches_window(vrt_path: Union[str, Path], ref_slc: Union[str, Path],
                       window: Tuple[int, int, int, int],
                       subdataset: Optional[str] = None) -> bool:
    """True when ``vrt_path`` covers exactly pixel ``window`` of ``ref_slc``.

    Used to reject a stale VRT left by an older run (e.g. a full-extent VRT
    when the config now sets a bbox): only its size and geotransform are
    checked, never its pixels.
    """
    try:
        ds = gdal.Open(str(vrt_path), gdal.GA_ReadOnly)
        if ds is None:
            return False
        x0, y0, w, h = (int(v) for v in window)
        try:
            got_size = (ds.RasterXSize, ds.RasterYSize)
            got_gt = ds.GetGeoTransform(can_return_null=True)
        finally:
            ds = None
        if got_size != (w, h):
            return False
        src_gt, _ = _get_geotransform(_format_nc_filename(ref_slc, subdataset))
        expected = window_geotransform(src_gt, x0, y0)
    except Exception:
        return False
    if expected is None:
        return got_gt is None
    if got_gt is None or len(got_gt) != len(expected):
        return False
    return all(abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
               for a, b in zip(got_gt, expected))


class VRTInterferogram:
    """Native VRT interferogram — replacement for dolphin.interferogram.VRTInterferogram.

    Uses GDAL's ``VRTDerivedRasterBand`` with ``PixelFunctionType="cmul"`` to
    compute the complex interferogram from two SLC files.

    Supports the same interface used by generate_ifgram.py:
      - Constructor: creates a VRT from two SLC files.
      - ``from_vrt_file()``: loads from an existing VRT.
      - ``load()``: materialises the VRT into a numpy array.

    ``window`` ``(x0, y0, w, h)`` builds the VRT over that pixel sub-region of
    the SLCs only: the dataset extent is ``w`` x ``h``, its geotransform is
    shifted to the window corner, and the sources are read through
    ``<SrcRect>/<DstRect>`` -- so a reader never touches the pixels outside it.
    ``None`` (default) keeps the full SLC extent.
    """

    def __init__(
        self,
        ref_slc: Union[str, Path],
        sec_slc: Union[str, Path],
        path: Union[str, Path],
        outdir: Optional[Union[str, Path]] = None,
        verify_slcs: bool = True,
        write: bool = True,
        subdataset: Optional[str] = None,
        resolve_paths: bool = True,
        use_relative: bool = False,
        window: Optional[Tuple[int, int, int, int]] = None,
        **kwargs,
    ):
        self.ref_slc = Path(ref_slc)
        self.sec_slc = Path(sec_slc)
        self.vrt_path = Path(path)
        self.subdataset = subdataset
        self.use_relative = use_relative
        self.window = tuple(int(v) for v in window) if window is not None else None

        # Format for GDAL (handle HDF5 subdatasets)
        self._ref_gdal_str = _format_nc_filename(self.ref_slc, subdataset)
        self._sec_gdal_str = _format_nc_filename(self.sec_slc, subdataset)

        if verify_slcs:
            xsize1, ysize1 = _get_raster_xysize(self._ref_gdal_str)
            xsize2, ysize2 = _get_raster_xysize(self._sec_gdal_str)
            if xsize1 != xsize2 or ysize1 != ysize2:
                raise ValueError(
                    f"SLC dimensions mismatch: ref {xsize1}x{ysize1} "
                    f"vs sec {xsize2}x{ysize2}"
                )

        if write:
            self._write_vrt()

    def _write_vrt(self):
        """Write the VRT file to disk."""
        self.vrt_path.parent.mkdir(parents=True, exist_ok=True)
        if self.vrt_path.exists():
            self.vrt_path.unlink()

        xsize, ysize = _get_raster_xysize(self._ref_gdal_str)
        gt, srs = _get_geotransform(self._ref_gdal_str)

        rel = "1" if self.use_relative else "0"

        # Optional read-time window: the VRT covers only this sub-region.
        window_block = ''
        out_xsize, out_ysize = xsize, ysize
        out_gt = gt
        if self.window is not None:
            x0, y0, w, h = self.window
            if (x0 < 0 or y0 < 0 or w <= 0 or h <= 0
                    or x0 + w > xsize or y0 + h > ysize):
                raise ValueError(
                    f"VRT window {self.window} outside source extent "
                    f"{xsize}x{ysize}")
            out_xsize, out_ysize = w, h
            out_gt = window_geotransform(gt, x0, y0)
            window_block = (
                f'\n            <SrcRect xOff="{x0}" yOff="{y0}" '
                f'xSize="{w}" ySize="{h}"/>'
                f'\n            <DstRect xOff="0" yOff="0" '
                f'xSize="{w}" ySize="{h}"/>'
            )

        # a radar-coordinate SLC has no georeferencing: emit no SRS/GeoTransform
        # rather than GDAL's default identity transform
        geo_block = ''
        if out_gt is not None:
            gt_str = ', '.join(str(x) for x in out_gt)
            geo_block = (f'    <SRS>{srs}</SRS>\n'
                         f'    <GeoTransform>{gt_str}</GeoTransform>\n')

        content = _VRT_TEMPLATE.format(
            xsize=out_xsize,
            ysize=out_ysize,
            geo_block=geo_block,
            rel=rel,
            ref_slc=self._ref_gdal_str,
            sec_slc=self._sec_gdal_str,
            window_block=window_block,
        )

        with open(self.vrt_path, 'w') as f:
            f.write(content)

        logger.info("Created VRT interferogram: %s", self.vrt_path)

    def load(self) -> np.ndarray:
        """Materialise the VRT into a numpy complex array."""
        ds = gdal.Open(str(self.vrt_path), gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"Cannot open VRT: {self.vrt_path}")
        data = ds.GetRasterBand(1).ReadAsArray()
        ds = None
        if data.dtype not in (np.complex64, np.complex128):
            data = data.view(np.complex64)
        return data

    @property
    def shape(self):
        """Return (rows, cols) of the VRT raster."""
        xsize, ysize = _get_raster_xysize(str(self.vrt_path))
        return (ysize, xsize)

    @staticmethod
    def from_vrt_file(vrt_path: str) -> "VRTInterferogram":
        """Load an existing VRT file as a VRTInterferogram instance."""
        vrt_path = Path(vrt_path)
        ref_slc = None
        sec_slc = None
        subdataset = None

        try:
            with open(vrt_path) as f:
                content = f.read()
            # Parse SimpleSource elements to extract source filenames
            sources = re.findall(
                r'<SourceFilename[^>]*>([^<]+)</SourceFilename>',
                content,
            )
            if len(sources) >= 2:
                ref_slc = sources[0]
                sec_slc = sources[1]
                # HDF5 / NETCDF subdataset pattern, e.g.
                #   NETCDF:"f.h5":"//data/VV"   or   HDF5:"f.h5"://data/VV
                m = re.match(r'(?:HDF5|NETCDF):"([^"]+)":(?:"?//?)?(.+?)"?$',
                             ref_slc)
                if m:
                    ref_slc = m.group(1)
                    subdataset = m.group(2)
        except Exception:
            pass

        inst = object.__new__(VRTInterferogram)
        inst.vrt_path = vrt_path
        inst.ref_slc = Path(ref_slc) if ref_slc else None
        inst.sec_slc = Path(sec_slc) if sec_slc else None
        inst._ref_gdal_str = ref_slc or str(vrt_path)
        inst._sec_gdal_str = sec_slc or str(vrt_path)
        inst.subdataset = subdataset
        inst.use_relative = False
        inst.window = None
        return inst
