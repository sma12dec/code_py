##ipython MUSER_L_fits_plt_spec_image.py
'''To read and plot MUSER-L spec.fits and image.fits
'''
# ==================================================
# To read and plot MUSER-L spec.fits
# ==================================================
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time
import matplotlib.dates as mdates


# MUSER spec fits file
spec_fitsfile = 'D:/MDRH/burst event/event_20251002/MUSER-L.spec.YY.flare_id_20251002020907.fits'
# Open the FITS file
hdulist = fits.open(spec_fitsfile)
hdulist.info()
print(hdulist.info())
# Spectrum is in the Primary HDU
spec = hdulist[0].data  # shape: (Nfreq, Ntime)
# Frequencies in MHz
fmhz = hdulist['FMHZ'].data['FMHZ'] # shape: (Nfreq,)
print(fmhz)
# Times in JD, convert to matplotlib-friendly format
times_jd = hdulist['TIME'].data['TIME'] # shape: (Ntime,)


# =========================plotting
# Optionally convert JD to datetime for nicer plotting
times = Time(times_jd, format='jd').to_datetime()
print(times.shape)
print(times[12000])
# Plot the dynamic spectrum
plt.figure(figsize=(10,6))
plt.pcolormesh(times, fmhz, 10 * np.log10(spec), shading='auto')
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
plt.xlabel('Time')
plt.ylabel('Frequency [MHz]')
plt.title('MUSER-L Dynamic Spectrum')
plt.colorbar(label='Flux (arbitrary units)')
plt.tight_layout()
plt.show()
plt.close()
hdulist.close()



# ==================================================
# To read and plot MUSER-L image.fits
# ==================================================


# # =========================
# # To read image.conbined.fits and plot
# # =========================
from astropy.io import fits
import sunpy.map
import numpy as np

# Open the FITS file
img_fitsfile = "D:/MDRH/burst event/event_20250128/20250128_080100-080300_01/1/MUSER-L.image.I.20250128_080103_900_combined.fits"  # replace with your file
hdul = fits.open(img_fitsfile)

# Inspect the HDU list
hdul.info()
print(hdul.info())
# This will show something like:
# No.    Name      Ver    Type      Cards   Dimensions   Format
#   0  PRIMARY       1 PrimaryHDU      79   (256, 256, 1, 1, 4)   float32   
#   1  FMHZ          1 ImageHDU         7   (4,)   float32   
#   2  BMAJ          1 ImageHDU         7   (4,)   float32   
#   3  BMIN          1 ImageHDU         7   (4,)   float32   
#   4  BPA           1 ImageHDU         7   (4,)   float32   
# Read the data
primary_data = hdul[0].data       # shape: (n_spw, 1, 1, ny, nx)
rimage_data = np.squeeze(primary_data, axis=(1,2))  # remove axes 1 and 2
rheader = hdul[0].header
freq_mhz = hdul['FMHZ'].data      # full frequency array in MHz
image_time_str = hdul[0].header['DATE-OBS']
BMAJ = hdul['BMAJ'].data
BMIN = hdul['BMIN'].data
BPA = hdul['BPA'].data
#print(BMAJ, BMIN, BPA)
print(freq_mhz)


# To Sunpy map
finx = 10 # This it the first frequency channel, one can change this find
muser_map = sunpy.map.Map(rimage_data[finx,:,:], rheader)
#print(rimage_data[1, 0:10, 0:10])

# =========================plotting
# Sunpy map plotting
muser_map.plot(cmap='viridis')
# Draw the solar disk (limb)
muser_map.draw_limb(color='white')
plt.show()
# Close the FITS file
hdul.close()








