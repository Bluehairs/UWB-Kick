#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
import pyqtgraph as pg
from pyqtgraph import QtCore, QtGui
os.environ["QT_QPA_PLATFORM"] = "windows"
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "D:\Project\python\kick\脚踢算法\pyqt\.venv\Lib\site-packages\PyQt5\Qt5\plugins"
# 设置Qt平台参数
os.environ["QT_QPA_PLATFORM"] = "windows"
matplotlib.use('Qt5Agg')  # 强制Matplotlib使用Qt后端

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False


class RadarVisualizer:
    def __init__(self):
        # 初始化pyqtgraph窗口
        self.pg_window = pg.GraphicsLayoutWidget()
        self.snr_plot = self.pg_window.addPlot(title="距离-速度-信噪比图")
        self.snr_image = pg.ImageItem()
        self.snr_plot.addItem(self.snr_image)

        # 配置颜色映射
        cmap = pg.colormap.get('viridis')
        self.color_bar = pg.ColorBarItem(values=(0, 50), colorMap=cmap)
        self.color_bar.setImageItem(self.snr_image)

        # 坐标轴参数
        self.max_range = 10  # 最大显示距离（厘米）
        self.max_velocity = 5  # 最大显示速度（米/秒）
        self.snr_plot.setXRange(0, self.max_range)
        self.snr_plot.setYRange(-self.max_velocity, self.max_velocity)

        # 初始化Matplotlib窗口
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlabel("样本序号")
        self.ax.set_ylabel("模值")
        self.ax.set_title("实时IQ数据模值")
        self.ax.grid(True)

        # 信号处理参数
        self.fft_window_size = 8  # FFT分析窗口大小
        self.cir_buffer = np.zeros((self.fft_window_size, 8), dtype=np.complex128)
        self.buffer_index = 0

    def update_snr_plot(self, snr_matrix):
        """更新距离-速度热力图"""
        self.snr_image.setImage(snr_matrix)
        self.color_bar.setLevels((np.nanmin(snr_matrix), np.nanmax(snr_matrix)))

    def update_waveform(self, mag_data, frame_count):
        """更新实时波形图"""
        self.ax.cla()
        self.ax.grid(True)
        self.ax.set_title(f"实时IQ数据模值 (帧计数：{frame_count})")
        self.ax.plot(range(1, 9), mag_data, marker='o', linestyle='-')

        # 添加数据标签
        for x, y in zip(range(1, 9), mag_data):
            self.ax.text(x, y, f'{y:.2f}', ha='center', va='bottom', fontsize=8, color='red')

        plt.pause(0.001)


def list_available_ports():
    ports = serial.tools.list_ports.comports()
    available_ports = [port.device for port in ports]
    if available_ports:
        print("可用串口:")
        for p in available_ports:
            print("  ", p)
    else:
        print("未找到可用串口。")
    return available_ports


def three_byte_to_int(bytes_data):
    """将3字节大端有符号整数转换为Python整数"""
    sign_bit = bytes_data[0] & 0x80
    if sign_bit:
        extended = b'\xFF' + bytes_data
    else:
        extended = b'\x00' + bytes_data
    return int.from_bytes(extended, byteorder='big', signed=True)


def parse_frame(frame_bytes):
    """解析数据帧"""
    if len(frame_bytes) != 60:
        return []

    if frame_bytes[0:2] != b'\x5A\xA5' or frame_bytes[-2:] != b'\xA5\x5A':
        return []

    data_block = frame_bytes[9:-3]
    samples = []

    for i in range(8):  # 每帧8个样本
        sample_start = i * 6
        sample = data_block[sample_start:sample_start + 6]

        I_val = three_byte_to_int(sample[0:3])
        Q_val = three_byte_to_int(sample[3:6])
        samples.append(complex(I_val, Q_val))

    return samples


def main():
    # 初始化雷达可视化
    visualizer = RadarVisualizer()
    visualizer.pg_window.show()

    # 串口配置
    ports = list_available_ports()
    if not ports:
        print("未找到可用串口，程序退出。")
        return

    port = "COM28" if "COM28" in ports else ports[0]
    ser = serial.Serial(port=port, baudrate=1000000, timeout=0.1)
    print(f"已打开串口 {port}")

    buffer = bytearray()
    FRAME_LEN = 60
    frame_count = 0
    all_iq = []

    try:
        while True:
            # 读取串口数据
            if ser.in_waiting:
                buffer.extend(ser.read(ser.in_waiting))

            # 处理完整帧
            while len(buffer) >= FRAME_LEN:
                frame = buffer[:FRAME_LEN]
                buffer = buffer[FRAME_LEN:]

                # 解析数据
                samples = parse_frame(frame)
                if not samples:
                    continue

                frame_count += 1
                all_iq.append(samples)

                # 更新波形图
                mag_data = [abs(c) for c in samples]
                visualizer.update_waveform(mag_data, frame_count)

                # 填充缓冲区
                if visualizer.buffer_index < visualizer.fft_window_size:
                    visualizer.cir_buffer[visualizer.buffer_index] = samples
                    visualizer.buffer_index += 1
                else:
                    # 执行雷达信号处理
                    range_fft = np.fft.fft(visualizer.cir_buffer, axis=0)
                    velocity_fft = np.fft.fft(range_fft, axis=1)
                    power = np.abs(velocity_fft) ** 2
                    noise = np.median(power)
                    snr = 10 * np.log10(power / (noise + 1e-12))

                    # 更新热力图
                    visualizer.update_snr_plot(snr.T)

                    # 滑动窗口
                    visualizer.cir_buffer[:-1] = visualizer.cir_buffer[1:]
                    visualizer.buffer_index = visualizer.fft_window_size - 1

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n正在关闭...")
    finally:
        ser.close()
        np.save("IQ_complex.npy", np.array(all_iq, dtype=np.complex128))
        plt.ioff()
        plt.show()
        visualizer.pg_window.close()
        print("数据已保存到IQ_complex.npy")


if __name__ == '__main__':
    main()