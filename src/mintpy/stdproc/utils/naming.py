#!/usr/bin/env python3
############################################################
# Program is part of MintPy / slc2ifg (moved from insarflow)  #
# Copyright (c) 2026, Zhenli Tang, Zhang Yunjun            #
# Author: Zhenli Tang, 2026                                #
############################################################
"""
Canonical file/directory naming for the slc2ifg pipeline.

Fixed structures (this module is the single source of truth):

SLC products (``slc_dir``):
    isce2:  ``slc_dir/yyyymmdd.slc``
    isce3:  ``slc_dir/yyyymmdd.slc.tif``  or  ``slc_dir/yyyymmdd.slc.h5``

Interferogram products (``intf_dir``):
    isce2:  ``intf_dir/date_pair/xxx.int``
            ``intf_dir/date_pair/xxx.unw``
            ``intf_dir/date_pair/xxx.unw.conncomp``
            ``intf_dir/date_pair/xxx.cpx.coh``        (complex coherence)
            ``intf_dir/date_pair/xxx.phsig.coh``      (phase-sigma coherence)
    isce3:  same with ``.tif`` appended: ``xxx.int.tif``, ``xxx.unw.tif``,
            ``xxx.unw.conncomp.tif``, ``xxx.cpx.coh.tif``, ``xxx.phsig.coh.tif``

where ``date_pair`` = ``{date1}_{date2}`` and the interferogram variant
``xxx`` is one of:

    fullres   — no processing applied
    mli       — multilooked only
    filt      — filtered only
    filt_mli  — multilooked + filtered

The full-resolution product of the single-burst engine chain is a lazy
``{variant}.int.vrt`` (see :func:`ifg_vrt_path`): it is windowed to
``slc2ifg.bbox`` when set and its pixels are computed on read, so no
full-resolution ``{variant}.int.tif`` is written.  ``stitch`` still writes a
materialised ``fullres.int.tif`` for multi-burst runs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple, Union

# ------------------------------------------------------------------------
# Variants & constants
# ------------------------------------------------------------------------
#: Interferogram variants in canonical order
IFG_VARIANTS: Tuple[str, ...] = ("fullres", "mli", "filt_mli", "filt")

#: Coherence product kinds
COH_KIND_CPX = "cpx"
COH_KIND_PHSIG = "phsig"
COH_KINDS: Tuple[str, ...] = (COH_KIND_CPX, COH_KIND_PHSIG)

#: Raster product kinds living in a date-pair directory
PRODUCT_KINDS: Tuple[str, ...] = ("int", "unw", "conncomp", "coh")

#: Date-pair pattern: 20240107_20240119 (may appear as a prefix of filenames)
DATE_PAIR_RE = re.compile(r"(\d{8})[-_](\d{8})")


def is_valid_variant(name: str) -> bool:
    """Return True if ``name`` is one of the canonical variants."""
    return name in IFG_VARIANTS


def is_date_pair_dir(name: str) -> bool:
    """Return True if ``name`` looks like a ``{date1}_{date2}`` directory."""
    return bool(DATE_PAIR_RE.match(name) and len(DATE_PAIR_RE.match(name).group(0)) == len(name))


def extract_date_pair(name: str) -> Optional[str]:
    """Extract ``{date1}_{date2}`` from a string (filename, dir name or path)."""
    m = DATE_PAIR_RE.search(name)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return None


# ------------------------------------------------------------------------
# SLC naming
# ------------------------------------------------------------------------
def slc_pattern(processor: str) -> str:
    """Glob pattern of the RAW input SLCs of a processor.

    isce2 -> ``*.slc`` (ISCE2 topsApp ENVI); isce3 -> ``*.slc.*`` (matches both
    ``.slc.tif`` and ``.slc.h5``).

    NOTE: this is the *input* pattern.  The pipeline's own SLC products (e.g.
    the output of the ``crop_slc`` stage) are always GeoTIFF for both
    processors - use :func:`slc_product_pattern` for those.
    """
    if processor == "isce2":
        return "*.slc"
    return "*.slc.*"


def slc_product_pattern() -> str:
    """Glob pattern of the pipeline's own SLC products (always GeoTIFF)."""
    return "*.slc.tif"


def slc_patterns(processor: str) -> Tuple[str, ...]:
    """Candidate SLC patterns for a directory that may hold raw inputs or the
    pipeline's own products: the product pattern first, then the raw one."""
    return (slc_product_pattern(), slc_pattern(processor))


def slc_file(date: str, processor: str = "isce3") -> str:
    """Canonical pipeline SLC filename for a date: ``yyyymmdd.slc.tif``.

    Both processors write GeoTIFF: isce2 radar products simply carry no
    georeferencing.  ``processor`` is kept in the signature (and ignored) so
    existing call sites keep working; the ``.h5`` form is an INPUT variant of
    OPERA CSLC only.
    """
    return f"{date}.slc.tif"


# ------------------------------------------------------------------------
# Product extension helpers
# ------------------------------------------------------------------------
def _ext(processor: str, suffix: str) -> str:
    """Append ``.tif`` (``suffix`` already includes the leading dot).

    All slc2ifg products are GeoTIFF for both processors; ``processor`` is kept
    in the signature (and ignored) for backward-compatible call sites.
    """
    return f"{suffix}.tif"


def int_ext(processor: str) -> str:
    """Extension of wrapped interferograms: ``.int`` / ``.int.tif``."""
    return _ext(processor, ".int")


def unw_ext(processor: str) -> str:
    """Extension of unwrapped interferograms: ``.unw`` / ``.unw.tif``."""
    return _ext(processor, ".unw")


def conncomp_ext(processor: str) -> str:
    """Extension of connected-component files: ``.unw.conncomp`` / ``.unw.conncomp.tif``."""
    return _ext(processor, ".unw.conncomp")


def coh_ext(processor: str, kind: str = COH_KIND_PHSIG) -> str:
    """Extension of coherence files.

    Complex coherence uses the ``.cpx`` infix, phase-sigma the ``.phsig``
    infix: ``xxx.cpx.coh[.tif]`` / ``xxx.phsig.coh[.tif]``.
    """
    if kind not in COH_KINDS:
        raise ValueError(f"Unknown coherence kind '{kind}', expected {COH_KINDS}")
    return _ext(processor, f".{kind}.coh")


def sig_ext(processor: str = "isce3") -> str:
    """Extension of the phase-sigma (phase standard deviation) raster written
    next to the phase-sigma coherence when ``keep_sigma`` is on:
    ``xxx.phsig.sigma[.tif]``."""
    return _ext(processor, ".phsig.sigma")


# ------------------------------------------------------------------------
# Date-pair directory helpers
# ------------------------------------------------------------------------
def date_pair_dir(output_dir: Union[str, Path], date1: str, date2: str) -> Path:
    """Path of the ``{date1}_{date2}`` subdirectory under ``output_dir``."""
    return Path(output_dir) / f"{date1}_{date2}"


def glob_date_pair_dirs(output_dir: Union[str, Path]) -> List[Path]:
    """List ``{date1}_{date2}`` subdirectories directly under ``output_dir``."""
    out = Path(output_dir)
    if not out.is_dir():
        return []
    return sorted(
        p for p in out.iterdir()
        if p.is_dir() and is_date_pair_dir(p.name)
    )


# ------------------------------------------------------------------------
# Full product paths
# ------------------------------------------------------------------------
def ifg_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of the wrapped interferogram ``{date_pair}/{variant}.int[.tif]``."""
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}{int_ext(processor)}"


def ifg_vrt_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of the lazy interferogram VRT ``{date_pair}/{variant}.int.vrt``.

    ``generate_ifgram`` writes this VRT directly over the SLCs — windowed to
    ``slc2ifg.bbox`` when set — and the pixels are computed on read by GDAL's
    ``VRTDerivedRasterBand``; no full-resolution ``.int.tif`` is materialised
    in the single-burst engine path.
    """
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}.int.vrt"


def unw_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of the unwrapped phase ``{date_pair}/{variant}.unw[.tif]``."""
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}{unw_ext(processor)}"


def conncomp_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of connected components ``{date_pair}/{variant}.unw.conncomp[.tif]``."""
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}{conncomp_ext(processor)}"


def coh_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    kind: str = COH_KIND_PHSIG,
    processor: str = "isce3",
) -> Path:
    """Path of a coherence raster ``{date_pair}/{variant}_{kind}.coh[.tif]``."""
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    if kind not in COH_KINDS:
        raise ValueError(f"Unknown coherence kind '{kind}', expected {COH_KINDS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}{coh_ext(processor, kind)}"


def sigma_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of the phase-sigma (phase std-dev) raster
    ``{date_pair}/{variant}.phsig.sigma[.tif]``."""
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / f"{variant}{sig_ext(processor)}"


#: Infixes of atmosphere-corrected products (appended to the base product name)
ATM_INFIX = ".atm"


def atm_path(
    output_dir: Union[str, Path],
    date1: str,
    date2: str,
    variant: str = "fullres",
    processor: str = "isce3",
) -> Path:
    """Path of an atmosphere-corrected unwrapped phase
    ``{date_pair}/{variant}.atm.unw[.tif]`` (e.g. ``filt_mli.atm.unw.tif``).

    The variant is inherited from the input unwrapped phase it derives from.
    """
    if not is_valid_variant(variant):
        raise ValueError(f"Invalid variant '{variant}', expected one of {IFG_VARIANTS}")
    return date_pair_dir(output_dir, date1, date2) / (
        f"{variant}{ATM_INFIX}{unw_ext(processor)}")


# ------------------------------------------------------------------------
# Parsing helpers (filename -> variant)
# ------------------------------------------------------------------------
def strip_product_extensions(name: str, processor: str) -> str:
    """Remove known product extensions from a filename, returning the variant.

    ``fullres.int.tif`` / ``fullres.int.vrt`` -> ``fullres``;
    ``mli.phsig.coh`` -> ``mli`` (the ``.cpx``/``.phsig`` coherence infix is
    also removed).
    """
    stem = name
    # Remove the trailing container extension (GeoTIFF or lazy VRT)
    for trailing in (".tif", ".vrt"):
        if stem.endswith(trailing):
            stem = stem[: -len(trailing)]
            break
    # Remove product extension (check .unw.conncomp before .unw/.conncomp)
    for prod_ext in (".unw.conncomp", ".conncomp", ".int", ".unw", ".coh", ".sigma"):
        if stem.endswith(prod_ext):
            stem = stem[: -len(prod_ext)]
            break
    # Remove coherence infix (and other product infixes such as .atm)
    for infix in (".cpx", ".phsig", ATM_INFIX):
        if stem.endswith(infix):
            stem = stem[: -len(infix)]
            break
    return stem


def variant_of(filename: Union[str, Path], processor: str = "isce3") -> str:
    """Return the canonical variant of a product file, defaulting to ``fullres``."""
    variant = strip_product_extensions(Path(filename).name, processor)
    return variant if is_valid_variant(variant) else "fullres"


def next_variant(variant: str, stage: str) -> str:
    """Map an input variant to the output variant of a processing stage.

    Parameters
    ----------
    variant : str
        Input interferogram variant.
    stage : {'multilook', 'filter'}
        Processing stage applied.

    Returns
    -------
    str
        ``multilook``: fullres->mli, filt->filt_mli, (mli/filt_mli unchanged)
        ``filter``:   fullres->filt, mli->filt_mli, (filt/filt_mli unchanged)
    """
    if stage == "multilook":
        return "mli" if variant == "fullres" else (
            "filt_mli" if variant == "filt" else variant)
    elif stage == "filter":
        return "filt" if variant == "fullres" else (
            "filt_mli" if variant == "mli" else variant)
    raise ValueError(f"Unknown stage '{stage}', expected 'multilook' or 'filter'")
