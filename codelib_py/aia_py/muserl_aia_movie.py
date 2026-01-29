
##ipython MUSER_L_Image_fits_to_movie.py
'''
Plot MUSER-L image overlaid on AIA 131 image, and spec plot
All from the standard fits file
ax1 = rmap/aiamap
ax2 = spec
ax3 = zoom-in aiamap
ax4 = lascomap
Input:
    image/spec fits files
Output:
    movie.mp4
History:
    2025-09 Xingyao Chen
        Initial creation of this script
'''
import os
import re
from glob import glob
import pandas as pd
from astropy.io import fits
import matplotlib
import hvpy
from hvpy.datasource import DataSource
import sunpy.map
from astropy.time import Time
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from astropy.wcs import WCS
import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import Helioprojective
from aiapy.calibrate import normalize_exposure, register, update_pointing
from reproject import reproject_interp
import matplotlib.colors as mcolors
from matplotlib.dates import AutoDateLocator, AutoDateFormatter, DateFormatter, num2date, MinuteLocator
# plt.rcParams.update({'font.weight': 'medium'})#'font.size': 12, semibold
from matplotlib.patches import Rectangle



def download_aia_level1_fits(trange=None, fits_folder="./data/aia_fits/", wave=131, cadence=timedelta(minutes=1)):
    """
    Download AIA Level 1 FITS files from JSOC for a given time range.

    Parameters
    ----------
    trange : list of str, start and end times in ISO format, e.g., ["2025-06-18T04:38:00", "2025-06-18T04:41:00"]
    fits_folder : str, Folder to save downloaded FITS files.
    wave : int or str, AIA wavelength identifier, e.g., 131, 171, 193, 1600, 1700, or "hmi".
    cadence : timedelta, desired cadence (default: 1 minute).

    Returns
    -------
    downloaded_files : list of pathlib.Path, paths to downloaded FITS files.
    """
    import drms
    if trange is None or len(trange) != 2:
        raise ValueError("trange must be a list of [start_time, end_time] in ISO format.")
    # Parse wavelength
    if isinstance(wave, str) and wave.lower() == "hmi":
        wave_int = "hmi"
    else:
        wave_int = int(wave)
    # Ensure output folder
    fits_folder = Path(fits_folder).expanduser()
    fits_folder.mkdir(parents=True, exist_ok=True)
    # Setup JSOC client
    jsoc_email = "mtianxiang@gmail.com"
    # jsoc_email = os.environ.get("JSOC_EMAIL")
    if jsoc_email is None:
        raise RuntimeError("Please set your JSOC_EMAIL environment variable, e.g. export JSOC_EMAIL='your@email'.")
    client = drms.Client(email=jsoc_email)
    # Build query string
    tstart, tend = trange
    if wave_int == "hmi":
        updated_qstr = f"hmi.M_45s[{tstart}TAI-{tend}TAI]"
    elif wave_int in [1600, 1700]:
        updated_qstr = f"aia.lev1_uv_24s[{tstart}Z-{tend}Z][?WAVELNTH={wave_int} and EXPTIME<200?]{{image}}"
    else:
        updated_qstr = f"aia.lev1_euv_12s[{tstart}Z-{tend}Z][?WAVELNTH={wave_int} and EXPTIME<200?]{{image}}"
    keys = ["EXPTIME", "QUALITY", "T_OBS", "T_REC", "WAVELNTH"]
    # Query DRMS
    records, filenames = client.query(updated_qstr, key=keys, seg="image")
    if len(records) == 0:
        print("No records found.")
        return []
    print(f"{len(records)} records retrieved.")
    export = client.export(updated_qstr, method="url", protocol="fits", email='mtianxiang@gmail.com')#mtianxiang@gmail.com##suncasa-group@njit.edu
    downloaded_files = export.download(Path(fits_folder).expanduser().as_posix())
    aia_files = downloaded_files["download"].tolist()
    return aia_files
# files = download_aia_level1_fits(trange=["2025-06-18T04:38:00", "2025-06-18T04:41:00"], fits_folder="./", wave=131, cadence=timedelta(minutes=1))

def get_aia_level1_fits_path(filefolder=None, wavelength='131', trange=None):
    """
    Extract time information and file paths for AIA Level 1 FITS files.
    """
    # Pattern for Level 1 FITS files
    files = sorted(glob(os.path.join(filefolder, f"aia.lev1_euv_12s.*.{wavelength}.image_lev1.fits")))
    # Extract timestamps from filenames
    files_time = [os.path.basename(f).split('.')[2] for f in files]  # '2025-06-18T043808Z'
    # Convert to datetime objects
    files_datetime = [datetime.strptime(t, "%Y-%m-%dT%H%M%SZ") for t in files_time]
    # Apply time range filter if specified
    if trange is not None:
        tst = Time(trange[0]).to_datetime()
        ted = Time(trange[1]).to_datetime()
        ind = [i for i, dt in enumerate(files_datetime) if tst <= dt <= ted]
        files_list = [files[i] for i in ind]
        files_datetime = [files_datetime[i] for i in ind]
    else:
        files_list = files
    return files_datetime, files_list

def aia_prep_level1(aia_map):        
    # m = sunpy.map.Map(aiafile)
    m = aia_map
    m_updated_pointing = update_pointing(m)
    m_registered = register(m_updated_pointing)
    m_normalized = normalize_exposure(m_registered)
    aia_map = m_normalized
    return aia_map

def get_muserL_imgfits_path(filefolder=None, trange=None):
    """
    Extract time information and file paths for MUSER-L image data files.

    Parameters
    ----------
    filefolder : str, folder containing MUSER image combined files.
    trange : list of str, start and end times in ISO format, e.g.,["2025-06-18T04:38:00", "2025-06-18T04:41:00"]

    Returns
    -------
    files_datetime, files_list
    """    
    # gather files
    files = sorted(glob(os.path.join(filefolder, "MUSER-L.image.*_combined.fits")))
    # extract time part from filename
    files_time = [os.path.basename(f).split("MUSER-L.image.")[-1].split("_combined.fits")[0] for f in files]
    # parse into datetime with microseconds (last 3 digits are ms → add '000')
    files_datetime = [datetime.strptime(t, "%Y%m%d_%H%M%S_%f") for t in files_time]
    if trange is not None:
        tst = Time(trange[0]).to_datetime()
        ted = Time(trange[1]).to_datetime()
        ind = [i for i, dt in enumerate(files_datetime) if tst <= dt <= ted]
        files_list = [files[i] for i in ind]
        files_datetime = [files_datetime[i] for i in ind]
    else:
        files_list = files
    return files_datetime, files_list

def sunpymap_get_xycen(sunpymap, method="centroid", top_fraction=0.5):
    """
    Estimate flare center from a SunPy map.

    Parameters
    ----------
    sunpymap : sunpy.map.Map
    method : str
        "peak" -> location of maximum intensity
        "centroid" -> intensity-weighted centroid (default)
    top_fraction : float
        Fraction of peak intensity to define the "bright region" for centroid.
        For example, 0.5 means pixels >= 50% of max intensity are used.

    Returns
    -------
    xcen, ycen : estimated flare center in arcseconds (Helioprojective lon, lat).
    """
    data = sunpymap.data.astype(float)
    ny, nx = data.shape
    if method == "peak":
        max_idx = np.unravel_index(np.argmax(data), data.shape)
        ypix, xpix = max_idx
        coord = sunpymap.pixel_to_world(xpix*u.pixel, ypix*u.pixel)
        return float(coord.Tx.to("arcsec").value), float(coord.Ty.to("arcsec").value)
    elif method == "centroid":
        # define top-brightness region
        peak = data.max()
        threshold = peak * top_fraction
        mask = data >= threshold
        if np.sum(mask) == 0:
            # fallback: geometric center
            coord = sunpymap.pixel_to_world((nx/2.0)*u.pixel, (ny/2.0)*u.pixel)
            return float(coord.Tx.to("arcsec").value), float(coord.Ty.to("arcsec").value)
        y, x = np.indices(data.shape)
        xcen_pix = (x * data * mask).sum() / (data * mask).sum()
        ycen_pix = (y * data * mask).sum() / (data * mask).sum()
        coord = sunpymap.pixel_to_world(xcen_pix*u.pixel, ycen_pix*u.pixel)
        return float(coord.Tx.to("arcsec").value), float(coord.Ty.to("arcsec").value)
    else:
        raise ValueError("method must be 'peak' or 'centroid'")

def get_time_strings(trange=None, dt=10):
    '''
    trange = ['2023-12-31 21:30:00', '2023-12-31 22:30:00']
    time_str = get_time_string(trange=trange, dt=10)
    '''
    start_time = datetime.strptime(trange[0], '%Y-%m-%dT%H:%M:%S')
    end_time = datetime.strptime(trange[1], '%Y-%m-%dT%H:%M:%S')
    current_time = start_time
    time_strings = []
    while current_time <= end_time:
        time_strings.append(current_time.strftime('%Y-%m-%dT%H:%M:%S'))
        current_time += timedelta(seconds=dt)
    return time_strings

def sunpymap_get_sub_map(sunpymap, sunpymap_frame, xlim, ylim):
    if not isinstance(xlim, u.Quantity):
        xlim = xlim * u.arcsec
    if not isinstance(ylim, u.Quantity):
        ylim = ylim * u.arcsec
    bottom_left = SkyCoord(xlim[0], ylim[0], frame=sunpymap_frame.coordinate_frame)
    top_right = SkyCoord(xlim[1], ylim[1], frame=sunpymap_frame.coordinate_frame)
    sunpymap_sub = sunpymap.submap(bottom_left, top_right=top_right)
    return sunpymap_sub

def sunpymap_resized(sunpymap, zoom_factor=1):
    import scipy.ndimage
    '''sunpy.map resized'''
    # zoom_factor : New dimension over original dimension
    data = sunpymap.data.astype(float)   # <--- ensure float type
    header = sunpymap.meta.copy()
    nan_mask = np.isnan(data)
    data_no_nan = np.nan_to_num(data, nan=0.0)
    resized_data_no_nan = scipy.ndimage.zoom(data_no_nan, zoom_factor, order=3)
    resized_nan_mask = scipy.ndimage.zoom(nan_mask.astype(float), zoom_factor, order=0)
    # safely put back NaNs
    resized_data_no_nan = resized_data_no_nan.astype(float)
    resized_data_no_nan[resized_nan_mask > 0] = np.nan
    new_header = header.copy()
    new_header['cdelt1'] *= (data.shape[1] / resized_data_no_nan.shape[1])
    new_header['cdelt2'] *= (data.shape[0] / resized_data_no_nan.shape[0])
    new_header['crpix1'] = (header['crpix1'] - 1) * zoom_factor + 1
    new_header['crpix2'] = (header['crpix2'] - 1) * zoom_factor + 1
    resized_map = sunpy.map.Map(resized_data_no_nan, new_header)
    return resized_map

def sunpymap_enlarged(sunpymap, xrange_new, yrange_new):
    # the pixel sizes will not change
    # if x, yrange_new is smaller than sunpymap, new_map will be tailored size of sunpymap
    # if x, yrange_new is larger than sunpymap, new_map will be enlarged and blank beyond the orginal size
    if not isinstance(xrange_new, u.Quantity):
        xrange_new = xrange_new * u.arcsec
    if not isinstance(yrange_new, u.Quantity):
        yrange_new = yrange_new * u.arcsec
    x_size_new = int((np.diff(xrange_new) / sunpymap.scale.axis1).decompose().value)
    y_size_new = int((np.diff(yrange_new) / sunpymap.scale.axis2).decompose().value)
    # Create a new blank data array
    new_data = np.full((y_size_new, x_size_new), np.nan, dtype=sunpymap.data.dtype)
    # Determine the overlap between the new map and the old map
    x_start = int(((xrange_new[0] - sunpymap.bottom_left_coord.Tx) / sunpymap.scale.axis1).to(u.pix).value)
    y_start = int(((yrange_new[0] - sunpymap.bottom_left_coord.Ty) / sunpymap.scale.axis2).to(u.pix).value)
    x_end = x_start + sunpymap.data.shape[1]
    y_end = y_start + sunpymap.data.shape[0]
    # Determine where to place the old data in the new data array
    x_slice = slice(max(0, -x_start), min(x_size_new, -x_start + sunpymap.data.shape[1]))
    y_slice = slice(max(0, -y_start), min(y_size_new, -y_start + sunpymap.data.shape[0]))
    old_x_slice = slice(max(0, x_start), min(sunpymap.data.shape[1], x_start + x_size_new))
    old_y_slice = slice(max(0, y_start), min(sunpymap.data.shape[0], y_start + y_size_new))
    # Copy the data from the old map to the new data array
    new_data[y_slice, x_slice] = sunpymap.data[old_y_slice, old_x_slice]
    # Determine the offset from the original map
    x_offset = int(((xrange_new[0] - sunpymap.reference_coordinate.Tx) / sunpymap.scale.axis1).to(u.pix).value)
    y_offset = int(((yrange_new[0] - sunpymap.reference_coordinate.Ty) / sunpymap.scale.axis2).to(u.pix).value)
    # Copy the meta data from the old map to the new data array
    new_meta = sunpymap.meta.copy()
    new_meta['crpix1'] = -x_offset#center at [0, 0]
    new_meta['crpix2'] = -y_offset#
    # Create the new map
    new_map = sunpy.map.Map(new_data, new_meta)
    return new_map

def sunpymap_rectbox(sunpymap, xlim, ylim, ax1=None):
    coord0 = SkyCoord(xlim[0] * u.arcsec, ylim[0] * u.arcsec, frame=sunpymap.coordinate_frame)
    coord1 = SkyCoord(xlim[1] * u.arcsec, ylim[1] * u.arcsec, frame=sunpymap.coordinate_frame)
    x1_ROI, y1_ROI = [i.value for i in sunpymap.world_to_pixel(coord0)]
    x2_ROI, y2_ROI = [i.value for i in sunpymap.world_to_pixel(coord1)]
    # ax1 = plt.gca()
    rect = Rectangle((x1_ROI, y1_ROI), x2_ROI - x1_ROI, y2_ROI - y1_ROI, linewidth=0.5, edgecolor='red', facecolor='none')
    ax1.add_patch(rect)
    return

def rdata_smooth(rdata):
    from scipy.ndimage import gaussian_filter
    threshold = 0.005 * np.nanmax(rdata)
    mask = rdata > threshold
    smoothed_rdata = np.zeros_like(rdata)
    smoothed_rdata[mask] = gaussian_filter(rdata[mask], sigma=2)
    smoothed_rdata[~mask] = np.nan
    smoothed_rdata[smoothed_rdata < 0.02 * np.nanmax(rdata)] = np.nan
    return smoothed_rdata

def MUSERL_read_dspec(spec_fitsfile=None):
    # Open the FITS file
    hdulist = fits.open(spec_fitsfile)
    # Spectrum is in the Primary HDU
    spec = hdulist[0].data  # shape: (Nfreq, Ntime)
    # Frequencies in MHz
    fmhz = hdulist['FMHZ'].data['FMHZ']
    # Times in JD, convert to matplotlib-friendly format
    times_jd = hdulist['TIME'].data['TIME']
    # Optionally convert JD to datetime for nicer plotting
    times_astropy = Time(times_jd, format='jd')#.to_datetime()
    return times_astropy, fmhz, spec

def plt_format_t_axis(ax1=None, bymins=2):
    locator = AutoDateLocator(minticks=3)
    ax1.xaxis.set_major_locator(locator)
    formatter = AutoDateFormatter(locator)
    # formatter.scaled[1/24] = '%D %H'
    formatter.scaled[1/(24*60)] = '%H:%M:%S'
    ax1.xaxis.set_major_formatter(formatter)
    ax1.set_autoscale_on(False)
    ax1.minorticks_on()
    # ax1.xaxis.set_minor_locator(MinuteLocator(byminute=range(0, 60, bymins)))  # Minor ticks every 5 minutes
    ax1.xaxis.set_minor_formatter(DateFormatter(''))  # No labels
    return
def plt_spec_colorbar(ax1=None, fig=None, ph1=None):
    pos = ax1.get_position()
    cax = fig.add_axes([pos.x1+0.02, pos.y0 + 0.05, 0.02, pos.y1 - pos.y0 - 0.1])
    cbar = plt.colorbar(ph1, ax=ax1, cax=cax)#shrink=0.8, pad=0.05
    # cbar.set_label('Power (dB)')#fontsize=fontsize_pl/1.2, color='white'
    cbar.ax.tick_params(labelsize=matplotlib.rcParams["font.size"]/1.2)  # labelsize=fontsize_pl/1.2, Set the fontsize for tick labels
    return
def norm_format(data, plt_log=True, percentiles=(5, 95)):
    data = np.asarray(data)
    if plt_log:
        safe_data = np.where(data > 0, data, np.nan)
        vmin = np.nanpercentile(safe_data, percentiles[0])
        vmax = np.nanpercentile(safe_data, percentiles[1])
        if vmin <= 0 or np.isnan(vmin):
            vmin = np.nanmin(safe_data[safe_data > 0]) * 0.9
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=np.nanpercentile(data, percentiles[0]), vmax=np.nanpercentile(data, percentiles[1]))
    return norm
def MUSERL_plt_dspec(times_astropy, fmhz, spec, ax1=None, fig=None):
    """
    To plot the dynamic spectrum
    """
    x = times_astropy.plot_date
    ##mcolors.Normalize(), mcolors.LogNorm()
    # ph1 = ax1.pcolormesh(x, fmhz, horiz, 
    #     norm=mcolors.Normalize(vmin=np.nanpercentile(horiz, 5), vmax=np.nanpercentile(horiz, 95)), cmap='jet')
    ph1 = ax1.pcolormesh(x, fmhz, spec, norm=norm_format(spec), cmap='viridis')
    ax1.set_xlim(x[0], x[-1])
    ax1.set_ylabel("Frequency [MHz]")
    ax2.set_xlabel("Time [UT]")
    plt_format_t_axis(ax1=ax1)
    plt_spec_colorbar(ax1=ax1, fig=fig, ph1=ph1)
    return

def plt_img_colorbar(ax1=None, fig=None, freqs=None, freqs40=None, colors_spws=None):
    """
    Custom colorbar for manually colored contours
    """
    pos = ax1.get_position()
    cax = fig.add_axes([pos.x1 + 0.02, pos.y0 + 0.05, 0.02, pos.y1 - pos.y0 - 0.1])
    ncolors = len(freqs40)
    # Start all white
    cmap_custom = np.ones((ncolors, 4))  
    cmap_custom[:, :3] = 1.0
    # Map selected freqs -> nearest bin index in freqs40
    show_idx = [np.argmin(np.abs(freqs40 - f)) for f in freqs]
    cmap_custom[show_idx] = colors_spws[show_idx]
    # # Replace only those bins with the desired colors
    # for idx in show_idx:
    #     cmap_custom[idx] = colors_spws[idx]
    # Build colormap and norm
    cmap40 = mcolors.ListedColormap(cmap_custom)
    bounds = np.linspace(freqs40.min(), freqs40.max(), ncolors+1)
    norm = mcolors.BoundaryNorm(bounds, cmap40.N)
    # ScalarMappable for colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap40, norm=norm)
    sm.set_array([])
    # Place colorbar relative to ax1
    pos = ax1.get_position()
    # Colorbar with ticks only at special freqs
    cbar = fig.colorbar(sm, cax=cax, boundaries=bounds, ticks=freqs)
    cbar.set_label("")
    # cbar.set_label("Freq [MHz]")
    cbar.ax.tick_params(which='both', length=0)  # removes tick marks
    cbar.ax.yaxis.set_ticks_position('none')     # removes tick lines
    cbar.set_ticks(freqs)
    cbar.set_ticklabels([f"{f:.0f}" for f in freqs])
    cbar.ax.tick_params(labelsize=matplotlib.rcParams["font.size"]/1.2)
    cax.text(0.9, 1.01, "fMHz", ha='center', va='bottom', transform=cax.transAxes, fontsize=matplotlib.rcParams["font.size"]/1.1)
    return cmap40, norm, show_idx, cbar

def get_freq_bin_index(freq, freqs40):
    """
    Given a frequency (MHz), return the index of the closest freq40 bin.
    """
    return int(np.argmin(np.abs(freqs40 - freq)))

def gen_movie_from_images(video_name='./test.mp4', images_path='./', dorm_images=False):
    """
    Generate a movie from PNG images in a specified folder using ffmpeg.
    """
    import os
    import shutil
    import subprocess
    import tempfile
    from glob import glob
    results = {}
    png_files = sorted(glob(os.path.join(images_path, "MUSER-L.image*.jpg")))
    if not png_files:
        print(f"[ERROR] No PNG files found in {images_path}.")
        results = {"status": "failed", "video_path": None}
        return results
    temp_dir = tempfile.mkdtemp()
    print("[INFO] Temporary directory created:", temp_dir)
    try:
        # Create symlinks as sequentially numbered files for ffmpeg
        for i, f in enumerate(png_files):
            os.symlink(f, os.path.join(temp_dir, f"{i:04d}.jpg"))
        output_path = video_name
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", "6",
            "-i", os.path.join(temp_dir, "%04d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            output_path
        ]
        print("[INFO] Running ffmpeg command:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"[INFO] Movie generated at {output_path}")
        results = {"status": "success", "video_path": output_path}
        if dorm_images:
            for f in png_files:
                os.remove(f)
            print("[INFO] Original PNG images removed after movie generation.")
    except Exception as e:
        print(f"[ERROR] Movie generation failed: {e}")
        results = {"status": "failed", "video_path": None}
    finally:
        shutil.rmtree(temp_dir)
        print("[INFO] Temporary directory removed.")
    return results
# gen_movie_from_images(video_name=image_folder+'.mp4', images_path=image_folder)







# # =========================
# # Axis design
# # =========================
# # fig = plt.figure(figsize=(9, 9))##for 2*3 images and one spec
# fig = plt.figure(figsize=(6, 8))##for one image and one spec

# # axs = [[0.15, 0.40666667+0.03, 0.76/1.1, 0.57333333/1.1],
    [0.15, 0.06+0.03, 0.76/1.1, 0.28666667/1.1]]

# # =========================
# # Main
# # =========================

wavelnth = 131
workdir = "/D16/20251002/"
# event_str = "event_20251002"
aia_files_folder = f"{workdir}/aia/{wavelnth}/"
os.makedirs(aia_files_folder, exist_ok=True)
img_trange = ["2025-10-02T01:00:00", "2025-10-02T05:00:00"]
aia_files_all = download_aia_level1_fits(trange=img_trange, fits_folder=aia_files_folder, wave=wavelnth, cadence=timedelta(seconds=12))
