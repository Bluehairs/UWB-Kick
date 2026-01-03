#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
from datetime import datetime

os.environ["QT_QPA_PLATFORM"] = "windows"
matplotlib.use('TkAgg')  # 使用更快的图形后端

# 设置 matplotlib 字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

SAVE_DIR = r"D:\Project\python\kick\脚踢算法\pyqt\优智联数据"
def list_available_ports():
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]

# 新增信号处理函数 --------------------------------------------------
def moving_average_2d(arr, window_size, axis=0):
    """二维移动平均滤波器"""
    kernel = np.ones(window_size) / window_size
    if axis == 0:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr])
    else:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr.T]).T


def data_processing(data):
    """FFT处理"""
    return np.fft.fftshift(np.fft.fft(data, axis=1), axes=1)


def cfar(data, thres=10, guard=1, ref=8):
    """CFAR检测算法"""
    data = np.abs(data)
    cfar_mat = np.zeros_like(data, dtype=bool)
    num_range, num_doppler = data.shape

    # 距离维检测
    for i in range(num_doppler):
        data_slice = np.concatenate([data[:ref + guard, i][::-1],
                                     data[:, i],
                                     data[-ref - guard:, i][::-1]])
        for j in range(num_range):
            leading = data_slice[j: j + ref]
            trailing = data_slice[j + ref + 2 * guard: j + 2 * ref + 2 * guard]
            threshold = np.min([np.median(leading), np.median(trailing)])
            if data[j, i] > threshold * thres:
                cfar_mat[j, i] = True
    return cfar_mat


# 原始数据解析函数 --------------------------------------------------
def three_byte_to_int(bytes_data):
    sign_bit = bytes_data[0] & 0x80
    extended = bytes([0xFF if sign_bit else 0x00]) + bytes_data
    return int.from_bytes(extended, byteorder='big', signed=True)


def parse_frame(frame_bytes):
    if len(frame_bytes) != 60 or frame_bytes[:2] != b'\x5A\xA5' or frame_bytes[-2:] != b'\xA5\x5A':
        return []
    data_block = frame_bytes[9:-3]
    return [complex(
        three_byte_to_int(sample[0:3]),
        three_byte_to_int(sample[3:6])
    ) for sample in (data_block[i * 6:(i + 1) * 6] for i in range(8))]

# 主程序 ----------------------------------------------------------
def main():
    global dataT1
    global dataCIRs
    global dataCIRs_all
    global bufferID
    global dataFrame
    dataFrame = 0
    bufferID = 0
    dataT1=np.zeros((1020),dtype=complex)
    dataCIRs_all = np.zeros((1,30),dtype=complex)
    dataCIRs = np.zeros((1,30),dtype=complex)
    dataCIR = np.zeros((34,30),dtype=complex)
    oldId = 0
    cfarFlagCounter = 0
    cpdFlag = 0
    frameNum = 0
    filter_windows = 120

    ports = list_available_ports()
    if not ports:
        print("未找到可用串口，程序退出。")
        return

    try:
        ser = serial.Serial(port=ports[0], baudrate=1000000, timeout=0)
    except Exception as e:
        print("打开串口失败:", e)
        return

    # 初始化图形界面（改为4个子图）
    plt.ion()
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.1, right=0.95, hspace=0.5, wspace=0.4)  # 新增调整间距
    fig.suptitle('实时信号分析')

    # 子图1: 原始IQ模值
    axs[0, 0].set(xlabel="样本序号", ylabel="模值", title="原始IQ数据")
    axs[0, 0].set_xlim(-0.5, 7.5)
    line_iq, = axs[0, 0].plot([], [], 'o-', markersize=6)

    # 子图2: 时域波形
    axs[0, 1].set(title="距离门2时域波形", xlabel="时间", ylabel="幅度")
    line_time, = axs[0, 1].plot([], [])

    # 子图3: FFT分析
    axs[1, 0].set(title="时域", xlabel="", ylabel="angle")
    line_fft, = axs[1, 0].plot([], [])

    # 子图4: CFAR检测
    axs[1, 1].set(title="CFAR检测", xlabel="距离门", ylabel="多普勒")
    cfar_img = axs[1, 1].imshow(np.zeros((8, 8)), origin='lower', aspect='auto')

    # 数据缓存设置
    buffer = bytearray()
    all_iq = []
    history_buffer = np.zeros((256, 8), dtype=np.complex128)  # 存储历史数据
    frame_count = 0
    last_update = time.time()

    try:
        while True:
            # 读取串口数据
            while ser.in_waiting:
                buffer.extend(ser.read(ser.in_waiting))

            # 处理完整数据帧
            while len(buffer) >= 60:
                start = buffer.find(b'\x5A\xA5')
                if start == -1:
                    buffer.clear()
                    continue

                if start > 0:
                    del buffer[:start]  # 丢弃无效数据

                if len(buffer) < 60:
                    break

                frame = buffer[:60]
                if frame[-2:] != b'\xA5\x5A':
                    del buffer[:2]  # 可能头标错位
                    continue
                del buffer[:60]  # 移除已处理数据
                # 解析有效帧
                samples = parse_frame(frame)
                if samples:
                    frame_count += 1
                    all_iq.append(samples)
                    current_data = np.array(samples).reshape(1, -1)

                    # 更新历史缓存
                    history_buffer = np.roll(history_buffer, -1, axis=0)
                    history_buffer[-1] = current_data

                    # 计算模值
                    mag = np.abs(current_data).flatten()

                    # 控制刷新频率（最大30FPS）
                    if time.time() - last_update > 0.033:
                        # 更新原始IQ数据图
                        line_iq.set_data(range(0, 8), mag)
                        axs[0, 0].set_ylim(0, np.max(mag) * 1.2)

                        # 时域波形（显示最近128帧）
                        time_data = np.abs(history_buffer[:, 2])  # 选择第2个距离门
                        line_time.set_data(np.arange(len(time_data)), time_data)
                        axs[0, 1].set_xlim(0, len(time_data))
                        axs[0, 1].set_ylim(0, np.max(time_data) * 1.2)

                        if np.shape(history_buffer)[0] > 100:
                            # pass
                            axs[1, 0].cla()
                            dataCIRs_main = history_buffer.T
                            dataCIRs_main_average = np.angle(moving_average_2d(dataCIRs_main,filter_windows,0))
                            dataCIRs_main_average_plot = dataCIRs_main_average[7,]
                            axs[1, 0].plot(np.abs(dataCIRs_main_average_plot))


                        # FFT分析（最后128帧数据）
                        # fft_data = np.fft.fft(history_buffer[:, 4], axis=0)
                        # fft_mag = np.abs(np.fft.fftshift(fft_data))
                        # line_fft.set_data(np.arange(len(fft_mag)) - len(fft_mag) // 2,
                        #                   fft_mag)
                        # axs[1, 0].set_ylim(0, np.max(fft_mag) * 1.2)

                        # CFAR检测（最后16帧的全距离门）
                        cfar_input = np.abs(history_buffer[-16:]).T
                        cfar_result = cfar(cfar_input, thres=8)
                        cfar_img.set_data(cfar_result)
                        cfar_img.set_clim(0, 1)

                        fig.canvas.flush_events()
                        last_update = time.time()

            time.sleep(0.001)  # 降低CPU占用

    except KeyboardInterrupt:
        print("\n退出接收。")
    finally:
        ser.close()
        plt.ioff()

        if all_iq:
            os.makedirs(SAVE_DIR, exist_ok=True)
            filename = os.path.join(
                SAVE_DIR,
                f"IQ_RAW_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npy"
            )
            np.save(filename, np.array(all_iq, dtype=np.complex128))
            print(f"保存数据成功，共{len(all_iq)}帧，文件：{filename}")

        plt.show()


if __name__ == '__main__':
    main()