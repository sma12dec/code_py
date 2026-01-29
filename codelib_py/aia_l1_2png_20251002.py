```
# sma created on Dec 26 2025  (so far so good)
# pip install --upgrade sunpy aiapy
# conda install -c conda-forge sunpy aiapy
```

import os
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import Helioprojective
from astropy.visualization import AsinhStretch, ImageNormalize,ImageNormalize, LogStretch, PowerStretch,SqrtStretch

import sunpy.map
from sunpy.net import Fido, attrs as a
from aiapy.calibrate import correct_degradation, register, update_pointing
from aiapy.calibrate.utils import get_correction_table, get_pointing_table
from astropy.time import Time
import numpy as np
import glob
import matplotlib.colors as colors

from astropy.time import Time
from datetime import datetime, timedelta
from pathlib import Path

from astropy.wcs import WCS
from matplotlib.dates import AutoDateLocator, AutoDateFormatter, DateFormatter, num2date, MinuteLocator
from matplotlib.patches import Rectangle

from sunpy.visualization.colormaps import cm

# Find all FITS files in a directory
file_list0 = sorted(glob.glob('/mnt/D16/20251002/aia_raw/211/*.fits'))
file_list = file_list0[50:100]

files_time = [os.path.basename(f).split('.')[2] for f in file_list]  # '2025-06-18T043808Z'
# Convert to datetime objects
files_datetime = [datetime.strptime(t, "%Y-%m-%dT%H%M%SZ") for t in files_time]

    
# Load all files into a list of maps
map_list = [sunpy.map.Map(f) for f in file_list[:]]
len(map_list)

# print(f"Loaded {len(map_list)} maps.")
# print(map_list[0])
wavelength= map_list[0].meta['wavelnth']
print(f"From 'meta' dictionary: {wavelength} Å")

aia_map = sunpy.map.Map(file_list[0])
# wavelength_value = aia_map.wavelength.value

# Make range wide enough to get closest 3-hour pointing
jsoc_email = os.environ.get("masuli@nssc.ac.cn")
pointing_table = get_pointing_table("JSOC", time_range=(aia_map.date - 3 * u.h, aia_map.date + 3 * u.h))
aia_map_updated_pointing = update_pointing(aia_map, pointing_table=pointing_table)
# The same applies for the correction table.
correction_table = get_correction_table(source="JSOC")

level_1_maps = map_list
level_15_maps = []
for a_map in level_1_maps:
    map_updated_pointing = update_pointing(a_map, pointing_table=pointing_table)
    map_registered = register(map_updated_pointing)
    map_degradation = correct_degradation(map_registered, correction_table=correction_table)
    map_normalized = map_degradation / map_degradation.exposure_time
    bottom_left = SkyCoord(200 * u.arcsec, -1000 * u.arcsec, frame=map_normalized.coordinate_frame)
    top_right = SkyCoord(1200 * u.arcsec, 700 * u.arcsec, frame=map_normalized.coordinate_frame)
    map_cropped = map_normalized.submap(bottom_left, top_right=top_right)
    level_15_maps.append(map_cropped)
   # save as Level 1.5 FITS
    # --------------------------
    # The FITS header will be updated (e.g., LVL_NUM keyword changed to 1.5).
    output_filename = f"aia_{a_map.wavelength.value:.0f}_{a_map.date.strftime('%Y%m%d_%H%M%S')}_L1.5.fits"
    map_cropped.save(output_filename)
    print(f"Saved: {output_filename}")  
    
      
sequence = sunpy.map.Map(level_15_maps, sequence=True)

print(f"Last map shape: {level_15_maps[-1].data.shape}")
shape=level_15_maps[-1].data.shape
ratio_yx= shape[0]/shape[1]

# fig = plt.figure()
# For even more control over DPI (dots per inch)
# fig = plt.figure(figsize=(7, 7*ratio_yx), dpi=150)
# Setting figure size globally for all subsequent plots
#  plt.rcParams['figure.figsize'] = [12, 8]
#  plt.rcParams['figure.dpi'] = 100
#  plt.rcParams['font.size'] = 12

# ani = sequence.plot(axes=ax, norm=ImageNormalize(vmin=0, vmax=1e3, stretch=AsinhStretch()))
# ani = sequence.plot(axes=ax,clip_interval=(1, 99.99)*u.percent)
# LinearStretch	The default, linear mapping. Useful for data with a narrow, uniform range.
# PowerStretch (gamma stretch)	Applies a power law. A gamma < 1 brightens mid-tones, > 1 darkens them.
# SqrtStretch (PowerStretch with a=0.5)	Square root function. A specific, common case of PowerStretch.
# LogStretch	Compresses high-value data, revealing details in bright regions.
# AsinhStretch (already in use)	Compresses high values like a log stretch but behaves linearly near zero. Good for data with both faint and bright features.
# LuptonAsinhStretch	A modified asinh stretch with adjustable stretch and Q (softening) parameters.
# LuptonAsinhZscaleStretch	A LuptonAsinhStretch where the linear stretch is automatically calculated using the zscale algorithm.

fig = plt.figure(figsize=(7, 7*ratio_yx), dpi=150)

ax = fig.add_subplot(projection=sequence.maps[0])
ax.set_position([0.15, 0.1, 0.8, 0.9])
# Set sizes for specific elements on your axes
# ax.set_title('Your Sequence Title', fontsize=16)
ax.set_xlabel('Solar X [arcsec]', fontsize=12)
ax.set_ylabel('Solar Y [arcsec]', fontsize=12)
ax.tick_params(axis='both', labelsize=10)
# ani = sequence.plot(axes=ax, norm=ImageNormalize(vmin=1, vmax=1e3, stretch=LogStretch()))
# Define wavelength to normalization mapping
wavelength_norms = {
    131: (1, 1e3),
    171: (10, 1e4),
    211: (10, 5e3),
    94: (1, 500),
    304: (5, 5e3),
    335: (1, 1e3),
    193: (50, 3e3),
    # Add more wavelengths as needed
}
# Get normalization parameters (with default fallback)
vmin, vmax = wavelength_norms.get(wavelength, (1, 1e3))
# If wavelength not in dictionary, warn user
if wavelength not in wavelength_norms:
    print(f"Warning: Unknown wavelength '{wavelength}'. Using default vmin={vmin}, vmax={vmax}")
# Create animation
ani = sequence.plot(axes=ax, norm=ImageNormalize(vmin=vmin, vmax=vmax, stretch=LogStretch()))
#fig.tight_layout(pad=2.0)
fig.savefig('sequence_plot.png', dpi=200, bbox_inches='tight')
plt.show()

# Adjust the spacing around and between subplots
# fig.subplots_adjust(left=0.1, right=0.95, bottom=0.15, top=0.9, wspace=0.3, hspace=0.4)

# Create a high-res, large figure with a specific background
#fig = plt.figure(figsize=(14, 10), dpi=120, facecolor='white', edgecolor='k', num='SolarSequence')

################################

m_seq = sequence
# fig = plt.figure()
fig = plt.figure(figsize=(7, 7*ratio_yx), dpi=150)
ax = fig.add_subplot(projection=m_seq.maps[0])
ani = m_seq.plot(axes=ax, norm=ImageNormalize(vmin=0, vmax=5e3, stretch=LogStretch()))

plt.show()
################# let’s plot the difference maps.

m_seq_base = sunpy.map.Map([m - m_seq[0].quantity for m in m_seq[1:]], sequence=True)
m_seq_running = sunpy.map.Map(
    [m - prev_m.quantity for m, prev_m in zip(m_seq[1:], m_seq[:-1])],
    sequence=True
)



cmaps = {
    'base_diff': 'Greys_r',      # General difference
    'running_diff': 'RdBu_r',    # Red=positive, Blue=negative
    'flare': 'hot',              # Emphasize bright features
    'coronal_hole': 'viridis'    # Better contrast for dark features
}

# Adjust color limits dynamically
def auto_color_limits(diff_sequence, percentile=99):
    """Calculate vmin/vmax from data percentiles"""
    all_data = np.concatenate([m.data.flatten() for m in diff_sequence.maps])
    vmax = np.percentile(np.abs(all_data), percentile)
    return -vmax, vmax

vmin, vmax = auto_color_limits(m_seq_base, percentile=98)

ani = m_seq_base.plot(
    axes=ax,
    norm=colors.Normalize(vmin=vmin, vmax=vmax),
    cmap=cmaps['base_diff']
)

# fig = plt.figure(figsize=(7, 7*ratio_yx), dpi=150)
# ax = fig.add_subplot(projection=m_seq_base.maps[0])
# ani = m_seq_base.plot(axes=ax, title='Base Difference', norm=colors.Normalize(vmin=-200, vmax=200), cmap='Greys_r')
# plt.colorbar(extend='both', label=m_seq_base[0].unit.to_string())
 plt.show()

# Save as video file
ani.save('aia_difference_animation.mp4', 
         fps=6,           # Frames per second
         dpi=150,         # Resolution
         bitrate=1800)    # Quality
         
         # Save individual frames
for i, diff_map in enumerate(m_seq_base):
    diff_map.save(f'diff_frame_{i:03d}.fits')
    
# Create GIF (requires pillow)
ani.save('animation.gif', writer='pillow', fps=5)



######################### Then, we show the running difference map.


fig = plt.figure(figsize=(7, 7*ratio_yx), dpi=150)
ax = fig.add_subplot(projection=m_seq_running.maps[0])
ani = m_seq_running.plot(axes=ax, title='Running Difference', norm=colors.Normalize(vmin=-50, vmax=50), cmap='Greys_r')
plt.colorbar(extend='both', label=m_seq_running[0].unit.to_string())
plt.show()

