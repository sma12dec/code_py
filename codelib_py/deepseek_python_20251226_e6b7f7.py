import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.io import fits

import sunpy.map
from sunpy.net import Fido, attrs as a
from aiapy.calibrate import prep  # For calibrating AIA data to Level 1.5[citation:3]
import imageio
from pathlib import Path

def process_aia_sequence(file_list, submap_bottom_left, submap_top_right, base_index=0, output_dir='./aia_output/'):
    """
    Processes a sequence of AIA files to create calibrated submaps, difference images, and a movie.

    Parameters
    ----------
    file_list : list
        List of paths to AIA FITS files.
    submap_bottom_left, submap_top_right : `astropy.coordinates.SkyCoord`
        Coordinates defining the rectangular subregion to extract[citation:2].
    base_index : int, optional
        Index in the file_list to use as the base image for base difference.
        Default is 0 (the first image).
    output_dir : str, optional
        Directory to save all output files. Default is './aia_output/'.
    """

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 1. Read and calibrate all images
    print("Step 1: Loading and calibrating images...")
    calibrated_maps = []
    original_maps = []
    
    for i, fname in enumerate(file_list):
        print(f"  Processing {i+1}/{len(file_list)}: {Path(fname).name}")
        # Read the file into a SunPy Map
        aia_map = sunpy.map.Map(fname)
        original_maps.append(aia_map)
        
        # Calibrate using aiapy.calibrate.prep (creates Level 1.5 data)[citation:3]
        try:
            cal_map = prep(aia_map)
        except Exception as e:
            print(f"    Warning: Calibration failed for {fname}. Error: {e}. Using original map.")
            cal_map = aia_map
        calibrated_maps.append(cal_map)
    
    # 2. Create submaps from the calibrated full-disk images[citation:2]
    print("\nStep 2: Creating submaps...")
    submaps = []
    for cal_map in calibrated_maps:
        submap = cal_map.submap(submap_bottom_left, top_right=submap_top_right)
        submaps.append(submap)
    
    # 3. Create and save base difference and running difference images
    print("\nStep 3: Creating difference images...")
    base_map = submaps[base_index]
    png_frames = []  # To store PNG filenames for the movie
    
    for i, current_map in enumerate(submaps):
        print(f"  Processing frame {i+1}/{len(submaps)}")
        
        # ---- Create Base Difference ----
        # Subtract the fixed base image from the current image
        base_diff_data = current_map.data - base_map.data
        base_diff_map = sunpy.map.Map(base_diff_data, current_map.meta)
        
        # ---- Create Running Difference ----
        # Subtract the previous image from the current image
        if i > 0:
            prev_map = submaps[i-1]
            running_diff_data = current_map.data - prev_map.data
        else:
            # For the first frame, running difference is zero
            running_diff_data = np.zeros_like(current_map.data)
        running_diff_map = sunpy.map.Map(running_diff_data, current_map.meta)
        
        # ---- Save FITS Files ----
        # Save the processed submap
        submap_fits = f"{output_dir}submap_{i:04d}.fits"
        fits.writeto(submap_fits, current_map.data, current_map.meta, overwrite=True)
        
        # Save the base difference
        base_diff_fits = f"{output_dir}base_diff_{i:04d}.fits"
        fits.writeto(base_diff_fits, base_diff_data, current_map.meta, overwrite=True)
        
        # Save the running difference
        running_diff_fits = f"{output_dir}running_diff_{i:04d}.fits"
        fits.writeto(running_diff_fits, running_diff_data, current_map.meta, overwrite=True)
        
        # ---- Create Composite PNG ----
        fig = plt.figure(figsize=(18, 6))
        
        # Plot 1: Current Submap
        ax1 = fig.add_subplot(1, 3, 1, projection=current_map)
        current_map.plot(axes=ax1, title=f'Frame {i}: AIA Submap', vmin=np.percentile(current_map.data, 1), vmax=np.percentile(current_map.data, 99))
        current_map.draw_grid(axes=ax1, color='white', alpha=0.5)
        
        # Plot 2: Base Difference
        ax2 = fig.add_subplot(1, 3, 2, projection=base_diff_map)
        # Use a diverging colormap for difference images
        base_diff_map.plot(axes=ax2, cmap='RdBu', title=f'Base Diff (Frame {i} - {base_index})', vmin=-np.nanmax(np.abs(base_diff_data))/2, vmax=np.nanmax(np.abs(base_diff_data))/2)
        base_diff_map.draw_grid(axes=ax2, color='black', alpha=0.5)
        
        # Plot 3: Running Difference
        ax3 = fig.add_subplot(1, 3, 3, projection=running_diff_map)
        running_diff_map.plot(axes=ax3, cmap='RdBu', title=f'Running Diff (Frame {i} - {i-1})' if i>0 else 'Running Diff (First Frame)', vmin=-np.nanmax(np.abs(running_diff_data))/2 if i>0 else -1, vmax=np.nanmax(np.abs(running_diff_data))/2 if i>0 else 1)
        running_diff_map.draw_grid(axes=ax3, color='black', alpha=0.5)
        
        plt.tight_layout()
        
        # Save PNG
        png_filename = f"{output_dir}frame_{i:04d}.png"
        plt.savefig(png_filename, dpi=150, bbox_inches='tight')
        png_frames.append(png_filename)
        plt.close(fig)
    
    # 4. Create Movie from PNG frames
    print("\nStep 4: Creating movie...")
    if png_frames:
        movie_filename = f"{output_dir}aia_processing_movie.mp4"
        with imageio.get_writer(movie_filename, fps=5) as writer:
            for png_file in png_frames:
                image = imageio.imread(png_file)
                writer.append_data(image)
        print(f"  Movie saved as: {movie_filename}")
    
    print(f"\nProcessing complete! All files saved in: {output_dir}")
    
    return submaps, png_frames

# ==============================================
# Example usage of the function
# ==============================================

if __name__ == "__main__":
    from astropy.coordinates import SkyCoord
    
    # ----- Example 1: Use a pre-downloaded list of files -----
    # Assuming you have already downloaded files
    # file_list = ['aia_data_001.fits', 'aia_data_002.fits', ...]
    
    # ----- Example 2: Or, download files on the fly -----
    print("Downloading example AIA data...")
    # Search for AIA 171Å data over a 1-hour period
    result = Fido.search(
        a.Time('2023-11-01 12:00:00', '2023-11-01 13:00:00'),
        a.Instrument('AIA'),
        a.Wavelength(171 * u.angstrom),
        a.Sample(12 * u.minute)  # One image every 12 minutes
    )
    # Fetch the first 5 files from the result
    downloaded_files = Fido.fetch(result[0][0:5])
    file_list = list(downloaded_files)
    
    # Define the subregion coordinates (e.g., around an active region)
    # Coordinates are in arcseconds from Sun center
    submap_bottom_left = SkyCoord(-300 * u.arcsec, -300 * u.arcsec, frame=file_list[0].coordinate_frame)
    submap_top_right = SkyCoord(300 * u.arcsec, 300 * u.arcsec, frame=file_list[0].coordinate_frame)
    
    # Run the processing pipeline
    submaps, png_frames = process_aia_sequence(
        file_list=file_list,
        submap_bottom_left=submap_bottom_left,
        submap_top_right=submap_top_right,
        base_index=0,
        output_dir='./aia_processing_output/'
    )