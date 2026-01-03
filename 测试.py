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

SAVE_DIR = r"/pyqt/优智联数据"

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
    data_file = select_npy_file()
    if not data_file:
        print("未选择文件，程序退出。")
        return
    try:
        all_iq = np.load(data_file)
        print(f"加载成功: {os.path.basename(data_file)}")
        print(f"数据维度: {all_iq.shape} (帧数 × 每帧样本数)")
    except Exception as e:
        print("加载失败:", e)
        return

    for i in range(100,200):
        print(*all_iq[i])

if __name__ == '__main__':
    main()