#!/usr/bin/env python3
import time
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
from tkinter import Tk, filedialog
import os
from datetime import datetime

os.environ["QT_QPA_PLATFORM"] = "windows"
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "D:\Project\python\kick\脚踢算法\pyqt\.venv\Lib\site-packages\PyQt5\Qt5\plugins"


# 设置 matplotlib 字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

def select_npy_file():
    """弹出文件选择对话框选择npy文件"""
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="选择IQ数据文件",
        filetypes=[("NPY files", "*.npy"), ("All files", "*.*")]
    )
    root.destroy()
    return file_path

def main():
    # 文件选择
    data_file = select_npy_file()
    if not data_file:
        print("未选择文件，程序退出。")
        return

    try:
        all_iq = np.load(data_file)
        print(f"加载成功: {os.path.basename(data_file)}")
        print(f"数据维度: {all_iq.shape} (帧数 × 每帧样本数)")
        m = all_iq.shape[1]  # 获取每帧样本数
    except Exception as e:
        print("加载失败:", e)
        return

    # 初始化绘图
    plt.ion()
    fig, ax = plt.subplots()
    ax.set(xlabel="样本序号", ylabel="模值", title="实时 IQ 数据模值")
    ax.grid(True)

    # 动态生成绘图元素
    x_data = list(range(1, m+1))
    line, = ax.plot(x_data, np.zeros(m), 'o-')  # 初始化为m个点
    texts = [ax.text(0, 0, '', fontsize=8, color='red') for _ in range(m)]  # 生成m个文本标签

    # 性能优化设置
    fig.canvas.draw()
    plt.show(block=False)
    fig.canvas.flush_events()

    try:
        frame_interval = 0.1  # 严格100ms间隔
        next_frame_time = time.perf_counter()

        for frame_idx, samples in enumerate(all_iq, 1):
            # 严格定时控制
            now = time.perf_counter()
            if now < next_frame_time:
                time.sleep(max(0, next_frame_time - now - 0.002))  # 预留2ms缓冲
            while time.perf_counter() < next_frame_time:
                pass

            start_time = time.perf_counter()

            # 计算模值
            mag = [abs(complex(c)) if isinstance(c, (list, tuple, np.ndarray)) else abs(c) for c in samples]

            # 批量更新图形对象
            line.set_ydata(mag)
            for i, (x, y) in enumerate(zip(x_data, mag)):
                texts[i].set_text(f'{y:.2f}')
                texts[i].set_position((x, y))

            # 仅更新必要区域
            ax.draw_artist(line)
            for t in texts:
                ax.draw_artist(t)

            # 强制刷新显示
            fig.canvas.flush_events()

            # 更新下一帧时间（严格累加）
            next_frame_time += frame_interval

            # 动态调整坐标范围
            current_ymin, current_ymax = ax.get_ylim()
            new_ymax = max(mag) * 1.2 if len(mag) > 0 else 1.0
            if new_ymax > current_ymax or new_ymax < current_ymax * 0.8:
                ax.set_ylim(0, new_ymax)
                fig.canvas.draw_idle()

            # 更新标题
            ax.set_title(f"帧计数：{frame_idx} | 每帧样本数：{m}")

            # 误差补偿（处理超时情况）
            if (time.perf_counter() - start_time) > frame_interval:
                next_frame_time = time.perf_counter() + frame_interval

    except KeyboardInterrupt:
        print("\n回放终止")
    finally:
        plt.ioff()
        plt.show()

if __name__ == '__main__':
    main()