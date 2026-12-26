"""Render a GOES-Smoke style tile from a GOES ABI Level-1b scan, with the settings used for the GOES-Smoke images.

Bands   C01-C03 of the ABI L1b CONUS sector (PACUS for GOES-West)
Image   Satpy composite cimss_true_color_sunz_rayleigh with its standard enhancement; each band is resampled to the tile
        grid (nearest neighbor, the Satpy default) before the composite is computed
Grid    256 x 256 pixels at 1 km; Lambert conformal conic, origin 38.5 N 97.5 W, standard parallel 38.5 N, sphere of
        radius 6,371,229 m
8 bits  round(255 * value), clipped to [0, 255]; no per-tile contrast stretch
Rayleigh correction (pyspectral): the band wavelength is taken from the spectral response for GOES-16 and is the nominal
        band wavelength for GOES-17 and GOES-18

The ABI files are public: buckets noaa-goes16, noaa-goes17 and noaa-goes18, folder ABI-L1b-RadC/<year>/<day of year>/<hour>/.
The scan of each GOES-Smoke image is the column scan_id of the dataset's metadata.csv.

pip install -r requirements-render.txt
python scripts/render_goes_tile.py --abi-dir <folder with the C01, C02 and C03 files of the scan> --scan G16_s20182051202191 \
    --lat <tile center> --lon <tile center> --out tile.png
"""
import argparse
from pathlib import Path

import cartopy.crs as ccrs
import numpy as np
import pyspectral.rayleigh as rayleigh
from PIL import Image
from pyresample import create_area_def
from satpy import Scene
from satpy.enhancements.enhancer import get_enhanced_image

COMPOSITE = "cimss_true_color_sunz_rayleigh"
HALF_M = 128_000
SPHERE = ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229)
GRID = ccrs.LambertConformal(central_longitude=262.5, central_latitude=38.5, standard_parallels=(38.5, 38.5), globe=SPHERE)
_band_wavelength = rayleigh._get_rsr_wavelength_from_band_name


def _wavelength(platform, sensor, band):
    if platform != "GOES-16":
        raise KeyError("use the nominal band wavelength")     # handled by pyspectral / Satpy
    return _band_wavelength(platform, sensor, band)


def render(files, x, y):
    """files: the three ABI files of one scan; x, y: tile center in grid meters. Returns uint8 (256, 256, 3)."""
    rayleigh._get_rsr_wavelength_from_band_name = _wavelength
    scn = Scene(reader="abi_l1b", filenames=[str(f) for f in files])
    scn.load([COMPOSITE], generate=False)
    area = create_area_def("tile", GRID, resolution=1000, area_extent=[x - HALF_M, y - HALF_M, x + HALF_M, y + HALF_M])
    a = np.transpose(get_enhanced_image(scn.resample(area)[COMPOSITE]).data.compute().data, (1, 2, 0))
    return np.clip(np.round(np.nan_to_num(a, nan=0.0) * 255.0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abi-dir", required=True); ap.add_argument("--scan", required=True)
    ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(Path(a.abi_dir).glob(f"OR_ABI-L1b-RadC-*C0[123]_{a.scan}*.nc"))
    if len(files) != 3:
        raise SystemExit(f"expected the C01, C02 and C03 files of scan {a.scan} in {a.abi_dir}, found {len(files)}")
    x, y = GRID.transform_point(a.lon, a.lat, ccrs.Geodetic(globe=SPHERE))
    Image.fromarray(render(files, x, y)).save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
