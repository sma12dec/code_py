import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from sunpy import timeseries as ts
from sunpy.net import Fido
from sunpy.net import attrs as a

# --- 1. Define Time Range and Fetch Data ---
# GOES-18 (GOES-West) became operational in 2023. Data may be sparse before this date.
start_time ="" "2025-10-02 01:50"
end_time = "2025-10-02 02:50"  #  GOES 18
#start_time = "2017-07-09 06:00"
#end_time = "2017-07-09 13:00"
#start_time ="" "2025-01-31 05:30"
#end_time = "2025-01-31 09:00"  #  GOES 18

# Search for GOES-18 XRS data within the specified time range [citation:7]
result = Fido.search(a.Time(start_time, end_time),
                     a.Instrument("XRS"),
                     a.goes.SatelliteNumber(18))  # Satellite 18 = GOES-18

print(f"Search completed. Found {len(result[0])} file(s).")

# Download the files. A progress bar will appear.
downloaded_files = Fido.fetch(result)
print(f"Files downloaded: {downloaded_files}")

# --- 2. Load Data and Convert to DataFrame ---
goes_ts = ts.TimeSeries(downloaded_files, concatenate=True)
goes_df = goes_ts.to_dataframe()

# Keep only rows with the highest data quality flags for both channels
# Quality flag 0 indicates good, science-ready data [citation:1]
if 'xrsa_quality' in goes_df.columns and 'xrsb_quality' in goes_df.columns:
    goes_df = goes_df[(goes_df["xrsa_quality"] == 0) & (goes_df["xrsb_quality"] == 0)]
    print(f"Data filtered to high-quality points. Remaining rows: {len(goes_df)}")
else:
    print("Quality flag columns not found. Using all data.")
goes_dff = goes_df.loc[start_time:end_time]

# --- 3. Classify Flares Based on Peak XRS-B Flux ---
# Solar flare classification is based on the peak 1-8 Ångström (XRS-B) flux in Watts/m^2.
# The classes are: A (<1e-7), B (≥1e-7), C (≥1e-6), M (≥1e-5), X (≥1e-4) [citation:5]
def classify_flare(peak_flux):
    if peak_flux >= 1e-4:
        return 'X'
    elif peak_flux >= 1e-5:
        return 'M'
    elif peak_flux >= 1e-6:
        return 'C'
    elif peak_flux >= 1e-7:
        return 'B'
    else:
        return 'A'

# Find local maxima in the XRS-B data to identify potential flare peaks.
# A simple method: a point is a local max if it's greater than its immediate neighbors.
xrsb = goes_dff['xrsb'].values
local_max_indices = np.where((xrsb[1:-1] > xrsb[:-2]) & (xrsb[1:-1] > xrsb[2:]))[0] + 1
local_max_times = goes_dff.index[local_max_indices]
local_max_fluxes = xrsb[local_max_indices]

# Classify each local maximum
flare_list = []
for flare_time, flare_flux in zip(local_max_times, local_max_fluxes):
    flare_class = classify_flare(flare_flux)
    if flare_class in ['C', 'M', 'X']:  # Only list C-class or higher
        flare_list.append({'Time': flare_time, 'Peak Flux (W/m²)': flare_flux, 'Class': flare_class})

# Create a DataFrame for the flares found
flares_df = pd.DataFrame(flare_list)
if not flares_df.empty:
    flares_df = flares_df.sort_values('Time')
    print(f"\nFound {len(flares_df)} flare candidate(s) of class B or higher:")
    print(flares_df.to_string(index=False))
else:
    print("\nNo flares of class B or higher detected in this period.")

# --- 4. Create the Plot ---
fig, ax = plt.subplots(figsize=(14, 8))

# Plot the XRS-A (0.5-4 Å) and XRS-B (1-8 Å) data [citation:1]
# XRS-B is the standard channel for flare classification.
ax.plot(goes_dff.index, goes_dff['xrsb'], color='red', linewidth=1.5, label='XRS-B (1-8 Å)')
ax.plot(goes_dff.index, goes_dff['xrsa'], color='blue', linewidth=1.0, label='XRS-A (0.5-4 Å)', alpha=0.7)

# Set Y-axis to a logarithmic scale. This is essential for viewing flares across all classes.
ax.set_yscale('log')
ax.set_ylabel('X-ray Flux (W m$^{-2}$)', fontsize=12)
ax.set_xlabel('Time (UTC)', fontsize=12)
ax.set_title(f'GOES-18 X-ray Flux and Flare Classification\n{start_time} to {end_time}', fontsize=14, fontweight='bold')
ax.set_xlim([pd.Timestamp(start_time), pd.Timestamp(end_time)])
ax.set_ylim(1e-9, 1e-3)  # Focus up to X-class threshold

# Add colored, horizontal bands and labels for each flare class [citation:5]
# ax.axhspan(1e-7, 1e-6, color='lightgrey', alpha=0.3, label='B-Class Threshold')
# ax.axhspan(1e-6, 1e-5, color='yellow', alpha=0.2, label='C-Class Threshold')
# ax.axhspan(1e-5, 1e-4, color='orange', alpha=0.2, label='M-Class Threshold')
# ax.axhspan(1e-4, ax.get_ylim()[1], color='red', alpha=0.2, label='X-Class Threshold')

# Add text labels for the flare class boundaries on the right side of the plot
ylim = ax.get_ylim()
ax.text(ax.get_xlim()[1], 5e-8, 'A', ha='right', va='bottom', fontsize=9, color='gray')
ax.text(ax.get_xlim()[1], 5e-7, 'B', ha='right', va='center', fontsize=9, color='dimgray')
ax.text(ax.get_xlim()[1], 5e-6, 'C', ha='right', va='center', fontsize=9, color='goldenrod')
ax.text(ax.get_xlim()[1], 5e-5, 'M', ha='right', va='center', fontsize=9, color='darkorange')
ax.text(ax.get_xlim()[1], 5e-4, 'X', ha='right', va='center', fontsize=9, color='darkred', fontweight='bold')

# Mark the detected flare peaks on the plot
#if not flares_df.empty:
#    for idx, flare in flares_df.iterrows():
#        ax.plot(flare['Time'], flare['Peak Flux (W/m²)'], 'k*', markersize=12, markeredgewidth=1.5, markeredgecolor='black')
        # Add a text label slightly offset from the peak
#        ax.text(flare['Time'], flare['Peak Flux (W/m²)'] * 1.5, f"{flare['Class']}-Class",
#                ha='center', va='bottom', fontsize=10, fontweight='bold',
#                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8))

# Format the x-axis to neatly display dates
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d\n%H:%M'))
fig.autofmt_xdate()
ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
ax.legend(loc='upper left', fontsize=10)
plt.tight_layout()
plt.savefig('GOES_plot.png', dpi=300)
plt.show()

# --- 5. Save the Processed Data ---
# Create a base filename using the data's start time
base_filename = goes_df.index[0].strftime("GOES18_%Y%m%d_%H%M")

# 1. Save as CSV (Best for spreadsheets, quick inspection in text editors)
csv_filename = f"{base_filename}_filtered.csv"
goes_df.to_csv(csv_filename)
print(f"\nSaved clean, filtered data to CSV: {csv_filename}")
print(f"   Rows: {len(goes_df)}, Columns: {list(goes_df.columns)}")

