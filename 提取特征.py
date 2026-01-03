#!/usr/bin/env python3
import time
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
from tkinter import Tk, filedialog
from function import *

import os
from datetime import datetime

os.environ["QT_QPA_PLATFORM"] = "windows"
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "D:\Project\python\kick\脚踢算法\pyqt\.venv\Lib\site-packages\PyQt5\Qt5\plugins"

# 设置 matplotlib 字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

num_chirp = 34
top_k = 5  # 前5个点作为脚踢动作的特征点
range_res = 0.3  # 距离分辨率
doppler_res = 0.236  # 多普勒分辨率
doppler_bin = [2, 7]  # 裁剪的最小最大距离的行（速度维）index 0.548-2.329m/s
range_bin = [0, 10]  # 裁剪的最小最大距离的列（距离维）index 3m-3.9m
num_period = 8  # 每8个矩阵每一个检测周期，矩阵个数
counter = 0
feature_list = []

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
        print(f"正在加载文件: {os.path.basename(data_file)}")  # 修正这里！！！
        npy_data = np.load(data_file)
        print(f"加载成功")
        print(f"数据维度: {npy_data.shape} (帧数 × 每帧样本数)")
    except Exception as e:
        print("加载失败:", e)
        return

    for i in range(0, npy_data.shape[0], num_chirp):  # num_chirp==34 npy_data.shape:[m,8]
        if i + num_chirp <= npy_data.shape[0]:  # 不超过行数
            complex_data = npy_data[i:i + num_chirp, :].T  # 取num_chirp(34)行,每行8，即34*8;并转置成8*34
            # print(np.shape(complex_data))
            fft_data = doppler_fft(complex_data)  # 多普勒fft
            # print(np.shape(fft_data))
            clip_data = data_clip(fft_data, doppler_bin, range_bin)
            top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
            feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
            feature_list.append(feature)

            # if len(feature_list) == num_period:
            #     counter += 1
            #     input_data = np.concatenate(feature_list, axis=-1)
            #     first_output = np.matmul(input_data.reshape(1, 32), layer1_weights) + layer1_bias
            #     idx = np.where(first_output <= 0)
            #     first_output[idx] = first_output[idx] * 0.01
            #     second_output = np.matmul(first_output, layer2_weights) + layer2_bias
            #     pre_label = np.argmax(second_output, axis=-1)
            #     # idx = np.where(second_output <= 0)
            #     # second_output[idx] = second_output[idx] * 0.01
            #     # third_output = np.matmul(second_output, layer3_weights) + layer3_bias
            #     # pre_label = np.argmax(third_output, axis=-1)
            #     print('chirp:{}-{} kick:{}'.format((counter - 1) * num_chirp*num_period,
            #                                        counter*num_chirp*num_period,
            #                                        pre_label))
            #     feature_list = []

    for item in feature_list:
        print(item)

if __name__ == '__main__':
    main()

