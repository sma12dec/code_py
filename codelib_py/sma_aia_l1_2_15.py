

import os
import sunpy.map
from datetime import datetime
from astropy.coordinates import SkyCoord
import astropy.units as u
from aiapy.calibrate import update_pointing, register, correct_degradation
from aiapy.calibrate.utils import get_correction_table, get_pointing_table
import warnings

from functools import lru_cache
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
from sunpy.visualization.colormaps import color_tables
import glob

@lru_cache(maxsize=10)
def get_cached_pointing_table(obs_time_str, hours_window=3):
    """Cache pointing tables for frequently used times."""
    from astropy.time import Time
    obs_time = Time(obs_time_str)
    return get_pointing_table(
        "JSOC",
        time_range=(obs_time - hours_window * u.h, obs_time + hours_window * u.h)
    )
    
def save_aia_png_with_ctable(aia_map, output_dir="aia_pngs", dpi=150):
    """
    Plot and save a single AIA map using its standard AIA color table.
    
    Parameters
    ----------
    aia_map : sunpy.map.sources.AIAMap
        A Level 1.5 SunPy Map object.
    output_dir : str
        Directory to save the PNG file.
    dpi : int
        Resolution of the output PNG image.
    """
    # 1. Get wavelength and set up AIA colormap
    wavelength = int(aia_map.wavelength.value)
    
    # Mapping from wavelength to SunPy AIA colormap name
    aia_cmap_dict = {
        94: 'sdoaia94',
        131: 'sdoaia131',
        171: 'sdoaia171',
        193: 'sdoaia193',
        211: 'sdoaia211',
        304: 'sdoaia304',
        335: 'sdoaia335',
        1600: 'sdoaia1600',
        1700: 'sdoaia1700',
        4500: 'sdoaia4500'
    }
 
    wavelength_norms = {
        131: (1, 1e3),
        171: (10, 1e4),
        211: (10, 5e3),
        94: (1, 500),
        304: (5, 5e3),
        335: (1, 1e3),
        193: (20, 1e4),
    # Add more wavelengths as needed
    }
    # Get normalization parameters (with default fallback)
    vmin, vmax = wavelength_norms.get(wavelength, (1, 1e3))
    
    # Get the colormap, default to grayscale if wavelength not found
    cmap_name = aia_cmap_dict.get(wavelength, 'gray')
    aia_cmap = plt.get_cmap(cmap_name)
    
    # 2. Prepare data and set intelligent color scaling (LogNorm is standard for AIA)
    data = aia_map.data
    # Ignore invalid values for percentile calculation
    valid_data = data[np.isfinite(data)]
    
    # Use percentiles for robust min/max, avoiding extreme outliers
    vmin = np.percentile(valid_data, 5)
    vmax = np.percentile(valid_data, 99.5)
    # Ensure vmin is positive for LogNorm
    norm = colors.LogNorm(vmin=max(vmin, 1e-3), vmax=vmax)
    
    # 3. Create the figure and plot
    # Maintain correct aspect ratio for the map
    data_ratio = aia_map.data.shape[0] / aia_map.data.shape[1]
    fig_width = 10
    fig_height = fig_width * data_ratio
    
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(projection=aia_map)
    #ax = fig.add_subplot(projection=norm)
   
    # Plot with AIA colormap and normalization
    im = aia_map.plot(axes=ax, norm=norm, cmap=aia_cmap)

    # 4. Customize the plot
    # Create a descriptive title
    title_str = (f"SDO/AIA {wavelength} Å | "
                 f"{aia_map.date.strftime('%Y-%m-%d %H:%M:%S')} UTC | "
                 f"Level 1.5")
    ax.set_title(title_str, fontsize=12, color='black',pad=15)
    ax.set_xlabel('X (arcsec)', color='black')
    ax.set_ylabel('Y (arcsec)', color='black')


    # Add colorbar with label
    #cbar = plt.colorbar(im, ax=ax, extend='both', pad=0.03)
    #cbar.set_label('DN/s', rotation=270, labelpad=15)
    
    # Add a grid for better spatial reference
    ax.grid(True, color='white', linestyle=':', alpha=0.3)
    
    # 5. Save the figure
    os.makedirs(output_dir, exist_ok=True)
    timestamp = aia_map.date.strftime('%Y%m%d_%H%M%S')
    png_filename = os.path.join(output_dir, f"aia_{wavelength}_{timestamp}_L1.5.png")
    
    #plt.savefig(png_filename, dpi=dpi, bbox_inches='tight', facecolor='white')
    bbox_inches = (1, 1, fig_width, fig_height) # (left, bottom, width, height) in inches
    plt.savefig(png_filename, dpi=dpi, bbox_inches=bbox_inches, facecolor='white')
    plt.close(fig)  # Important: close the figure to free memory
    
    return png_filename    


def process_aia_to_level15(file_list, crop_region=None, output_dir="."):
    """
    Process AIA Level 1.0 files to Level 1.5 with proper calibration.
    
    Parameters
    ----------
    file_list : list
        List of AIA Level 1.0 FITS file paths
    crop_region : tuple, optional
        (x_min, x_max, y_min, y_max) in arcsec. Default: full disk
    output_dir : str
        Directory to save Level 1.5 files
        
    Returns
    -------
    level_15_maps : list
        List of processed SunPy Map objects
    """
    
    # Load all maps
    print(f"Loading {len(file_list)} AIA files...")
    map_list = [sunpy.map.Map(f) for f in file_list]
    
    # Verify all maps have same wavelength
    wavelengths = set(int(m.wavelength.value) for m in map_list)
    if len(wavelengths) > 1:
        warnings.warn(f"Multiple wavelengths detected: {wavelengths}")
    
    # Sort by observation time
    map_list.sort(key=lambda m: m.date)
    print(f"Time range: {map_list[0].date} to {map_list[-1].date}")
    
    
    # Get correction table (time-independent)
    jsoc_email = os.environ.get("masuli@nssc.ac.cn")
    print("Fetching AIA degradation correction table...")
    correction_table = get_correction_table(source="JSOC")
    
    # Process each map
    level_15_maps = []
    success_count = 0
    
    for i, a_map in enumerate(map_list):
        try:
            print(f"\n[{i+1}/{len(map_list)}] Processing {a_map.date}...")
            
            # Get pointing table for this specific observation time
            print("  Fetching pointing information...")
            pointing_table = get_pointing_table("JSOC",time_range=(a_map.date - 3 * u.h, a_map.date + 3 * u.h))
            # Use cached pointing table ## If you're processing many maps close in time, you can cache pointing tables
            # pointing_table = get_cached_pointing_table(
            #    str(a_map.date),  # Convert to string for caching
            #    hours_window=3
            #)

            
            # Calibration pipeline
            print("  Updating pointing...")
            map_updated = update_pointing(a_map, pointing_table=pointing_table)
            
            print("  Registering image...")
            map_registered = register(map_updated)
            
            print("  Applying degradation correction...")
            map_corrected = correct_degradation(map_registered, correction_table=correction_table)
            
            print("  Normalizing exposure...")
            map_normalized = map_corrected / map_corrected.exposure_time
            
            print("  Cropping region...")
          # Setup crop region (default to full disk if not specified)
            if crop_region is None:
             # Use your specified crop region
                crop_bottom_left = SkyCoord(-1200 * u.arcsec, -1200 * u.arcsec, frame=map_normalized.coordinate_frame)
                crop_top_right = SkyCoord(1200 * u.arcsec, 1200 * u.arcsec,frame=map_normalized.coordinate_frame)
            else:
                x_min, x_max, y_min, y_max = crop_region
                crop_bottom_left = SkyCoord(x_min * u.arcsec, y_min * u.arcsec, frame=map_normalized.coordinate_frame)
                crop_top_right = SkyCoord(x_max * u.arcsec, y_max * u.arcsec,frame=map_normalized.coordinate_frame) 
                
            map_cropped = map_normalized.submap(crop_bottom_left, top_right=crop_top_right)
            
            # Set Level 1.5 metadata
            map_cropped.meta['LVL_NUM'] = 1.5
            map_cropped.meta['PROCVER'] = 'aiapy'
            
            # Save file
            os.makedirs(output_dir, exist_ok=True)
            wavelength = int(a_map.wavelength.value)
            timestamp = a_map.date.strftime('%Y%m%d_%H%M%S')
            output_filename = os.path.join(output_dir,f"aia_{wavelength}_{timestamp}_L1.5.fits")
            
            map_cropped.save(output_filename,overwrite=True)
            
            # NEW: Save as PNG with AIA color table
             png_file = save_aia_png_with_ctable(map_cropped, output_dir="aia_pngs")
             print(f"Saved PNG:  {os.path.basename(png_file)}")
    
            level_15_maps.append(map_cropped)
            
            print(f"  ✓ Saved: {os.path.basename(output_filename)}")
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ Failed to process {os.path.basename(file_list[i])}: {e}")
            continue
    
    print(f"\n{'='*50}")
    print(f"SUCCESS: Processed {success_count}/{len(map_list)} files")
    print(f"FAILED: {len(map_list) - success_count} files")
    
    return level_15_maps




# Usage
if __name__ == "__main__":
    # Set your JSOC email
    import drms
    drms.Client(email="masuli@nssc.ac.cn")
    
    # Define crop region (x_min, x_max, y_min, y_max) in arcsec
    crop_region = (200, 1200, -1000, 700)  # Your specified region
    file_list0 = sorted(glob.glob('/mnt/D16/20251002/aia_raw/211/*.fits'))
    file_list = file_list0[50:52]

    # Process files
    level_15_maps = process_aia_to_level15(file_list=file_list,crop_region=crop_region,output_dir="./aia_level15")
    
    
    
    
    

