import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

# --- 1. READ the CSV File ---
# Replace 'your_data.csv' with the actual path to your file.
# Example: 'GOES18_20241002_0000_filtered.csv'
file_path = 'GOES18_20251002_0000_filtered.csv'

# Read the CSV, ensuring the first column is parsed as the datetime index
try:
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    print(f"Successfully loaded: {file_path}")
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"\nAvailable columns:\n{df.columns.tolist()}")
except FileNotFoundError:
    print(f"Error: File '{file_path}' not found. Please check the path.")
    exit()
except Exception as e:
    print(f"Error reading the file: {e}")
    exit()

# Optional: Apply quality filter if columns exist (as done originally)
# This ensures we are plotting the same cleaned data.
if 'xrsa_quality' in df.columns and 'xrsb_quality' in df.columns:
    df_clean = df[(df["xrsa_quality"] == 0) & (df["xrsb_quality"] == 0)].copy()
    print(f"Applied quality filter. Clean data points: {len(df_clean)} / {len(df)}")
else:
    df_clean = df  # Use all data if quality columns are missing
    print("No quality flag columns found. Plotting all data.")

# --- 2. PLOT the Data (XRS-A and XRS-B) ---
start_time = '2025-10-02 01:40'
end_time = '2025-10-02 02:50'  # 48-hour range for good flare chance

fig, ax = plt.subplots(figsize=(14, 7))

# Plot the two main X-ray channels
if 'xrsb' in df_clean.columns:
    ax.plot(df_clean.index, df_clean['xrsb'], color='red', linewidth=1.5, label='XRS-B (1-8 Å)')
if 'xrsa' in df_clean.columns:
    ax.plot(df_clean.index, df_clean['xrsa'], color='blue', linewidth=1.0, label='XRS-A (0.5-4 Å)', alpha=0.7)

# --- 3. Add Flare Classification Bands & Labels (Optional) ---
# This visual guide helps interpret the plot.
ax.set_yscale('log')  # Logarithmic scale is essential for flare data
ax.set_ylabel('X-ray Flux (W m$^{-2}$)', fontsize=12)
ax.set_xlabel('Time (UTC)', fontsize=12)

# Use the filename or a variable for the plot title
title_name = file_path.split('/')[-1]  # Gets just the filename from a path
ax.set_title(f'GOES X-ray Flux from {title_name}', fontsize=14, fontweight='bold')
ax.set_xlim([pd.Timestamp(start_time), pd.Timestamp(end_time)])

# Add colored horizontal bands for standard flare classes
ax.axhspan(1e-7, 1e-6, color='lightgrey', alpha=0.3, label='B')
ax.axhspan(1e-6, 1e-5, color='yellow', alpha=0.2, label='C')
ax.axhspan(1e-5, 1e-4, color='orange', alpha=0.2, label='M')
ax.axhspan(1e-4, ax.get_ylim()[1], color='red', alpha=0.2, label='X')

# Add text labels for the classes on the right side of the plot
ylim = ax.get_ylim()
ax.text(ax.get_xlim()[1], 5e-8, 'A', ha='right', va='bottom', fontsize=9, color='gray')
ax.text(ax.get_xlim()[1], 5e-7, 'B', ha='right', va='center', fontsize=9, color='dimgray')
ax.text(ax.get_xlim()[1], 5e-6, 'C', ha='right', va='center', fontsize=9, color='goldenrod')
ax.text(ax.get_xlim()[1], 5e-5, 'M', ha='right', va='center', fontsize=9, color='darkorange')
ax.text(ax.get_xlim()[1], 5e-4, 'X', ha='right', va='center', fontsize=9, color='darkred', fontweight='bold')

# --- 4. Format the Plot ---
# Improve the x-axis date formatting
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d\n%H:%M'))
fig.autofmt_xdate()  # Auto-rotate date labels

ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
ax.legend(loc='upper left', fontsize=10)
plt.tight_layout()
plt.show()

# --- 5. (Optional) Quick Data Summary ---
print("\n--- Data Summary ---")
if 'xrsb' in df_clean.columns:
    print(f"XRS-B (1-8 Å) Flux:")
    print(f"   Min: {df_clean['xrsb'].min():.2e} W/m²")
    print(f"   Max: {df_clean['xrsb'].max():.2e} W/m²")
    print(f"   Mean: {df_clean['xrsb'].mean():.2e} W/m²")
