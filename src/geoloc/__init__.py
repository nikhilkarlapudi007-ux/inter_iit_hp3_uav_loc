"""
geoloc
======
Dense cross-modal (thermal -> optical) geo-localisation core.

Pipeline (per image):
  1. ``geometry``  : undistort + orthorectify the thermal frame onto a north-up
                     ground grid using altitude, full attitude (yaw/pitch/roll),
                     the -90 deg camera mount and the intrinsics.  Scale and
                     rotation are thereby known; only translation is unknown.
  2. ``refmap``    : read the satellite mosaic window covering the 5 km
                     search radius (pre-built offline at a fixed m/px).
  3. ``features``  : polarity-invariant dense structural descriptors (CFOG:
                     channel features of oriented gradients) on both images.
  4. ``matcher``   : FFT cross-correlation over the whole search window
                     (coarse), then local refinement (fine) with small
                     rotation / scale hypotheses, sub-pixel peak.
  5. ``localizer`` : maps the UAV nadir point (not the image centre!) to
                     WGS-84 and computes a peak-distinctiveness confidence
                     used for the match / no_match decision.
"""

import os as _os

# Bounded GDAL raster block cache (default is 5 % of RAM per process); reads here are
# small windows, so 128 MB is plenty.  Set before any dataset is opened.
_os.environ.setdefault("GDAL_CACHEMAX", "128")
