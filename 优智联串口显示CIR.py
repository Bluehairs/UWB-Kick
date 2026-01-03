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

SAVE_DIR = r"E:\project\python\kick\优智联数据"


def list_available_ports():
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]


def select_port():
    ports = list_available_ports()
    if not ports:
        print("未找到可用串口，程序退出。")
        return None

    print("可用串口列表：")
    for i, port in enumerate(ports):
        print(f"[{i}] {port}")

    while True:
        try:
            idx = int(input("请选择串口序号: "))
            if 0 <= idx < len(ports):
                return ports[idx]
            else:
                print("序号无效，请重新输入。")
        except ValueError:
            print("请输入数字序号。")
        except KeyboardInterrupt:
            print("\n用户中断了输入过程，程序退出。")
            return None  # 如果被中断，就返回 None，退出程序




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


def main():
    port_to_use = select_port()
    if port_to_use is None:
        return

    try:
        ser = serial.Serial(port=port_to_use, baudrate=1000000, timeout=0)
    except Exception as e:
        print("打开串口失败:", e)
        return

    # 初始化图形界面
    plt.ion()
    fig, ax = plt.subplots()
    ax.set(xlabel="样本序号", ylabel="模值", title="实时 IQ 数据模值")
    ax.grid(True)
    ax.set_xlim(0.5, 8.5)  # 固定X轴范围
    ax.set_ylim(0, 30000)  # 初始Y轴范围

    # 初始化绘图对象
    line, = ax.plot([], [], 'o-', markersize=6)
    texts = [ax.text(i + 1, 0, '', ha='center', va='bottom', fontsize=8, color='red')
             for i in range(8)]

    buffer = bytearray()
    all_iq = []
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

                # 解析有效帧
                samples = parse_frame(frame)
                if samples:
                    frame_count += 1
                    all_iq.append(samples)
                    mag = [abs(c) for c in samples]

                    # 控制刷新频率（最大100FPS）
                    if time.time() - last_update > 0.01:
                        # 更新图形数据
                        line.set_data(range(1, 9), mag)

                        # 更新文本标签
                        max_mag = max(mag)
                        for i, (x, y) in enumerate(zip(range(1, 9), mag)):
                            texts[i].set_position((x, y))
                            texts[i].set_text(f'{y:.1f}')

                        # 动态调整Y轴范围
                        ax.set_ylim(0, max_mag * 1.2)
                        fig.canvas.flush_events()
                        last_update = time.time()

                del buffer[:60]  # 移除已处理数据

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
