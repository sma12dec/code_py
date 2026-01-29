import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
import sunpy.map
import aiapy.data.sample as sample_data
from aiapy.calibrate import register, update_pointing
from aiapy.calibrate.utils import get_pointing_table
import imageio
from pathlib import Path
import glob
from astropy.time import Time

def process_aia_pipeline(file_list, submap_bottom_left, submap_top_right, 
                         base_index=0, output_dir='./aia_output/', fps=3):
    """
    完整的AIA数据处理管道
    
    参数:
    ----------
    file_list : list
        AIA FITS文件路径列表
    submap_bottom_left, submap_top_right : SkyCoord
        子图区域坐标
    base_index : int
        基础图像索引（用于基础差值）
    output_dir : str
        输出目录
    fps : int
        视频帧率
    """
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"步骤1: 读取并配准 {len(file_list)} 个AIA文件...")
    
    # 加载并校准所有地图
    calibrated_maps = []
    for i, file_path in enumerate(file_list):
        print(f"  处理 {i+1}/{len(file_list)}: {Path(file_path).name}")
        
        # 1. 加载原始地图
        aia_map = sunpy.map.Map(file_path)
        
        # 2. 获取指向表并更新指向
        pointing_table = get_pointing_table("JSOC", 
                                          time_range=(aia_map.date - 12 * u.h, 
                                                     aia_map.date + 12 * u.h))
        aia_map_updated_pointing = update_pointing(aia_map, pointing_table=pointing_table)
        
        # 3. 配准图像
        aia_map_registered = register(aia_map_updated_pointing)
        
        calibrated_maps.append(aia_map_registered)
    
    print("步骤2: 创建子图...")
    # 创建子图
    submaps = []
    for cal_map in calibrated_maps:
        try:
            submap = cal_map.submap(submap_bottom_left, top_right=submap_top_right)
            submaps.append(submap)
        except:
            # 如果子图失败，使用完整图像
            submaps.append(cal_map)
    
    print("步骤3: 生成差值图像...")
    base_map = submaps[base_index]
    png_files = []
    
    for i, current_map in enumerate(submaps):
        print(f"  处理帧 {i+1}/{len(submaps)}")
        
        # 生成基础差值
        base_diff_data = current_map.data - base_map.data
        base_diff_map = sunpy.map.Map(base_diff_data, current_map.meta)
        
        # 生成运行差值
        if i > 0:
            running_diff_data = current_map.data - submaps[i-1].data
        else:
            running_diff_data = np.zeros_like(current_map.data)
        running_diff_map = sunpy.map.Map(running_diff_data, current_map.meta)
        
        # 保存FITS文件
        # 子图
        fits.writeto(f"{output_dir}submap_{i:04d}.fits", 
                    current_map.data, current_map.meta, overwrite=True)
        # 基础差值
        fits.writeto(f"{output_dir}base_diff_{i:04d}.fits", 
                    base_diff_data, current_map.meta, overwrite=True)
        # 运行差值
        fits.writeto(f"{output_dir}running_diff_{i:04d}.fits", 
                    running_diff_data, current_map.meta, overwrite=True)
        
        # 创建并保存PNG
        fig = plt.figure(figsize=(15, 5))
        
        # 子图
        ax1 = fig.add_subplot(131, projection=current_map)
        vmin1 = np.percentile(current_map.data, 1)
        vmax1 = np.percentile(current_map.data, 99)
        current_map.plot(axes=ax1, title=f'AIA 131Å\n帧 {i}', 
                        vmin=vmin1, vmax=vmax1, cmap='sdoaia131')
        
        # 基础差值
        ax2 = fig.add_subplot(132, projection=base_diff_map)
        diff_max = np.nanmax(np.abs(base_diff_data))/2
        diff_max = max(diff_max, 1)  # 避免零值
        base_diff_map.plot(axes=ax2, title=f'基础差值\n(帧 {i} - 帧 {base_index})',
                          cmap='RdBu', vmin=-diff_max, vmax=diff_max)
        
        # 运行差值
        ax3 = fig.add_subplot(133, projection=running_diff_map)
        if i > 0:
            run_max = np.nanmax(np.abs(running_diff_data))/2
            run_max = max(run_max, 1)
            running_diff_map.plot(axes=ax3, title=f'运行差值\n(帧 {i} - 帧 {i-1})',
                                cmap='RdBu', vmin=-run_max, vmax=run_max)
        else:
            running_diff_map.plot(axes=ax3, title='运行差值\n(第一帧)',
                                cmap='RdBu', vmin=-1, vmax=1)
        
        plt.tight_layout()
        png_file = f"{output_dir}frame_{i:04d}.png"
        plt.savefig(png_file, dpi=100, bbox_inches='tight')
        png_files.append(png_file)
        plt.close(fig)
    
    print("步骤4: 创建视频...")
    if png_files:
        # 创建视频
        movie_file = f"{output_dir}aia_movie.mp4"
        with imageio.get_writer(movie_file, fps=fps) as writer:
            for png_file in png_files:
                img = imageio.imread(png_file)
                writer.append_data(img)
        
        print(f"视频已保存: {movie_file}")
    
    # 生成处理摘要
    with open(f"{output_dir}processing_summary.txt", 'w') as f:
        f.write("AIA数据处理摘要\n")
        f.write("="*50 + "\n")
        f.write(f"处理文件数: {len(file_list)}\n")
        f.write(f"输出目录: {output_dir}\n")
        f.write(f"子图区域: {submap_bottom_left} 到 {submap_top_right}\n")
        f.write(f"基础图像索引: {base_index}\n")
        f.write(f"生成PNG帧数: {len(png_files)}\n")
        f.write(f"视频帧率: {fps} fps\n")
    
    print(f"\n处理完成！输出文件保存在: {output_dir}")
    print(f"- FITS文件: submap_*.fits, base_diff_*.fits, running_diff_*.fits")
    print(f"- PNG文件: frame_*.png")
    print(f"- 视频: aia_movie.mp4")
    print(f"- 摘要: processing_summary.txt")
    
    return submaps, png_files

# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 1. 读取文件列表（使用您的代码）
    file_list = sorted(glob.glob('/mnt/D16/20251002/aia_raw/131/*.fits'))
    
    if not file_list:
        print("未找到FITS文件！请检查路径。")
        exit()
    
    print(f"找到 {len(file_list)} 个文件")
    
    # 2. 加载一个样本地图用于获取坐标系
    sample_map = sunpy.map.Map(file_list[0])
    
    # 3. 定义子图区域（可根据需要调整）
    # 这里定义太阳中心附近400x400角秒的区域
    submap_bottom_left = SkyCoord(-400 * u.arcsec, -400 * u.arcsec, 
                                  frame=sample_map.coordinate_frame)
    submap_top_right = SkyCoord(400 * u.arcsec, 400 * u.arcsec, 
                                frame=sample_map.coordinate_frame)
    
    # 4. 运行处理管道
    submaps, png_files = process_aia_pipeline(
        file_list=file_list[:20],  # 先处理前20个文件（测试用）
        submap_bottom_left=submap_bottom_left,
        submap_top_right=submap_top_right,
        base_index=0,  # 使用第一帧作为基础
        output_dir='./aia_processed_131/',  # 输出目录
        fps=3  # 视频帧率
    )