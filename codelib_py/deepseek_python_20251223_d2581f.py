import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import matplotlib.gridspec as gridspec

# 假设已有 freq, spectra 来自 periodogram
# freq, spectra = signal.periodogram(ts.quantity('xrsa'), fs=0.25)

fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(3, 3, height_ratios=[1.5, 1, 1], hspace=0.35, wspace=0.3)

# ===== 面板1：主要频谱图（半对数坐标） =====
ax1 = plt.subplot(gs[0, :])
line = ax1.semilogy(freq, spectra, 
                   color='navy',        # 线条颜色
                   linewidth=1.8,       # 线宽
                   alpha=0.9,           # 透明度
                   label='XRS-A Power Spectrum')[0]  # 图例标签

# 标记特征频率范围
regions = [
    {'fmin': 0.001, 'fmax': 0.005, 'label': 'Ultra Low\n(>200s)', 'color': 'lightcoral'},
    {'fmin': 0.005, 'fmax': 0.02, 'label': 'Low Freq\n(50-200s)', 'color': 'lightyellow'},
    {'fmin': 0.02, 'fmax': 0.05, 'label': 'Medium\n(20-50s)', 'color': 'lightgreen'},
    {'fmin': 0.05, 'fmax': 0.125, 'label': 'High Freq\n(8-20s)', 'color': 'lightblue'}
]

for region in regions:
    ax1.axvspan(region['fmin'], region['fmax'], 
               alpha=0.2, color=region['color'], zorder=0)
    ax1.text((region['fmin']+region['fmax'])/2, 
             ax1.get_ylim()[0]*10, region['label'],
             ha='center', va='bottom', fontsize=9, color='darkred')

ax1.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Power Spectral Density\n(W/m²)²/Hz', fontsize=12, fontweight='bold')
ax1.set_title('GOES XRS-A Power Spectrum (SemilogY Plot)', 
              fontsize=14, fontweight='bold', pad=15)
ax1.grid(True, alpha=0.3, which='both', linestyle='--')
ax1.set_xlim([0, 0.125])  # 奈奎斯特频率
ax1.legend(loc='upper right', fontsize=10)

# ===== 面板2：双对数坐标对比 =====
ax2 = plt.subplot(gs[1, 0])
ax2.loglog(freq, spectra, 'r-', linewidth=1.5, alpha=0.8)
ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('Power (log)')
ax2.set_title('Log-Log Plot')
ax2.grid(True, alpha=0.3, which='both')

# 添加幂律拟合参考线
if len(freq) > 10:
    x_fit = freq[5:50]  # 选择中间频段
    y_fit = spectra[5:50]
    coeffs = np.polyfit(np.log(x_fit), np.log(y_fit), 1)
    ax2.loglog(x_fit, np.exp(coeffs[1]) * x_fit**coeffs[0], 
              'k--', alpha=0.7, linewidth=1, 
              label=f'Slope={coeffs[0]:.2f}')
    ax2.legend(fontsize=9)

# ===== 面板3：线性-线性坐标 =====
ax3 = plt.subplot(gs[1, 1])
ax3.plot(freq, spectra, 'g-', linewidth=1.5, alpha=0.8)
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('Power (linear)')
ax3.set_title('Linear-Linear Plot')
ax3.grid(True, alpha=0.3)
ax3.set_xlim([0, 0.125])

# ===== 面板4：累积功率谱 =====
ax4 = plt.subplot(gs[1, 2])
cumulative_power = np.cumsum(spectra) / np.sum(spectra)
ax4.plot(freq, cumulative_power, 'purple', linewidth=2, alpha=0.8)
ax4.set_xlabel('Frequency (Hz)')
ax4.set_ylabel('Cumulative Power Fraction')
ax4.set_title('Cumulative Power Distribution')
ax4.grid(True, alpha=0.3)
ax4.set_xlim([0, 0.125])
ax4.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
ax4.axhline(0.9, color='gray', linestyle=':', alpha=0.5)

# ===== 面板5：频谱峰值检测 =====
ax5 = plt.subplot(gs[2, :])
# 检测显著峰值
from scipy.signal import find_peaks
peaks, properties = find_peaks(spectra, 
                              height=np.percentile(spectra, 90),
                              distance=10)

# 绘制频谱和峰值
ax5.semilogy(freq, spectra, 'steelblue', linewidth=1.5, alpha=0.7, label='Spectrum')
ax5.semilogy(freq[peaks], spectra[peaks], 'ro', 
            markersize=8, markeredgecolor='darkred',
            label=f'Detected peaks ({len(peaks)})')

# 标注主要峰值
top_peaks = sorted(zip(spectra[peaks], peaks), reverse=True)[:5]
for power, peak_idx in top_peaks:
    freq_val = freq[peak_idx]
    period = 1.0/freq_val if freq_val > 0 else np.inf
    ax5.annotate(f'{period:.1f}s\n({freq_val:.3f}Hz)',
                xy=(freq_val, power),
                xytext=(10, 15), textcoords='offset points',
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                arrowprops=dict(arrowstyle='->', color='black', alpha=0.6))

ax5.set_xlabel('Frequency (Hz)', fontsize=11)
ax5.set_ylabel('Power (log)', fontsize=11)
ax5.set_title('Peak Detection in Power Spectrum', fontsize=12)
ax5.grid(True, alpha=0.2, linestyle=':')
ax5.legend(loc='upper right', fontsize=10)
ax5.set_xlim([0, 0.125])

plt.suptitle('Multi-perspective Spectral Analysis of Solar X-ray Data', 
             fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()