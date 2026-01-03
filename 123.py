import datetime
import os
from os.path import exists
from tkinter import Tk, filedialog

import numpy as np

from data_processor import *

out_path = r"D:\Project\python\kick\脚踢算法\pyqt\优智联数据\标注"
period = 8
doppler_bin = [4, 4]  # 裁剪的最小最大距离的行（速度维）
range_bin = [0, 3]  # 裁剪的最小最大距离的列（距离维）
top_k = 15  # 前5个点作为脚踢动作的特征点
range_res = 0.3  # 距离分辨率
doppler_res = 0.0555 # 多普勒分辨率
num_chirp = 34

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

def data_processing(temp_data, chirp_threshold, doppler_bin, rang_bin, top_k, range_res, doppler_res):
    feature = []
    for i in range(0, temp_data.shape[0], chirp_threshold):
        fft_data = doppler_fft(temp_data[i:i+chirp_threshold].T)
        clip_data = data_clip(fft_data, doppler_bin, rang_bin)
        top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
        period_feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
        feature.append(period_feature)

    return np.concatenate(feature, axis=-1)

def save_txt(data):
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    with open(out_path + "/data_label_{}.txt".format(top_k), "a") as f:
        np.savetxt(f, data.reshape(1, -1), fmt='%.5f')

def write_log(self, font_style, log_string):
    self.set_font(font_style[0], font_style[1], font_style[2])
    self.log_win.append(log_string)
    self.log_win.moveCursor(self.log_win.textCursor().End)
    if not os.path.exists(self.log_path):
        os.makedirs(self.log_path)
    with open(self.log_path + self.today + '_log.txt', "a") as f:
        f.write(log_string)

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
    except Exception as e:
        print("加载失败:", e)
        return

    for i in range(0, all_iq.shape[0], num_chirp):
        if i + num_chirp <= num_chirp * all_iq.shape[0]:
            first_frame = i
            stop_frame = i + period * num_chirp #8*34
            obj_id = 1

            current_complex_data = all_iq[first_frame: stop_frame]
            # print(current_complex_data)
            # (每一帧的特征维度 x 帧数)4*8
            processed_data = data_processing(current_complex_data, num_chirp, doppler_bin,range_bin, top_k, range_res,doppler_res)
            data_info = np.array([first_frame, stop_frame, num_chirp, period, obj_id])
            stack_data = np.concatenate([data_info, processed_data], axis=-1)
            save_txt(stack_data)
            draw_figure(processed_data, out_path, first_frame, stop_frame,obj_id, period, top_k)
            # font_style = ['red', "monospace", 11]
            # log_string = '[SUCCESS] 开始帧数:{:<10d} 停止帧数:{:<10d} ' \
            #              '标签: {} 写入成功 操作时间: {}\n'.format(first_frame, stop_frame, obj_id,
            #                                                        datetime.datetime.now())
            # write_log(font_style, log_string)
            first_frame = None
            stop_frame = None
            obj_id = None
            obj_name = None

if __name__ == '__main__':
    main()