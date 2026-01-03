import os
from tkinter import Tk, filedialog

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
import time


def dataProcessing(dataTemp):
    """FFT处理函数"""
    dataFFT = np.fft.fftshift(np.fft.fft(dataTemp, axis=1), axes=1)
    return dataFFT


def moving_average_2d(arr, window_size, axis=0):
    """二维滑动平均滤波"""
    kernel = np.ones(window_size) / window_size
    if axis == 0:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr])
    else:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr.T]).T


def cfar(data, Thres):
    """CFAR检测算法（增加分母保护）"""
    data = np.abs(data)
    GataCell = 1
    RefCell = 8
    Acell = GataCell + RefCell
    cfarRanMat = np.zeros(np.shape(data))
    cfarDopMat = np.zeros(np.shape(data))
    dopNum = np.shape(data)[1]
    rangeNum = np.shape(data)[0]

    # 距离维检测
    for ii in range(dopNum):
        data_range = data[:, ii]
        data_range2 = np.hstack((data_range[Acell:0:-1], data_range, data_range[-2:-2 - Acell:-1]))
        for jj in range(rangeNum):
            cut = data_range[jj]
            dataTemp1 = data_range2[jj:jj + RefCell + 1]
            dataTemp2 = data_range2[jj + Acell + GataCell + 1:jj + Acell * 2 + 1]
            tmp1 = np.sort(dataTemp1)
            tmp2 = np.sort(dataTemp2)
            idx = int(RefCell / 2)
            Ref = np.min((tmp1[idx], tmp2[idx]))
            # 添加分母有效性检查
            if Ref > 0 and (cut / Ref) >= Thres:
                cfarRanMat[jj][ii] = 1

    # 多普勒维检测
    for ii in range(rangeNum):
        data_dop = data[ii, :]
        data_dop2 = np.hstack((data_dop[-Acell:], data_dop, data_dop[0:Acell]))
        for jj in range(dopNum):
            cut = data_dop[jj]
            dataTemp1 = data_dop2[jj:jj + RefCell + 1]
            dataTemp2 = data_dop2[jj + Acell + GataCell + 1:jj + Acell * 2 + 1]
            tmp1 = np.sort(dataTemp1)
            tmp2 = np.sort(dataTemp2)
            idx = int(RefCell / 2)
            Ref = np.min((tmp1[idx], tmp2[idx]))
            # 添加分母有效性检查
            if Ref > 0 and (cut / Ref) >= Thres:
                cfarDopMat[ii][jj] = 1

    cfarMat = np.multiply(cfarRanMat, cfarDopMat)
    return cfarMat


def select_npy_file():
    """文件选择对话框"""
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="选择IQ数据文件",
        filetypes=[("NPY files", "*.npy"), ("All files", "*.*")]
    )
    root.destroy()
    return file_path


def main():
    """主程序（包含增强的异常处理）"""
    try:
        # 加载数据文件
        data_file = select_npy_file()
        if not data_file:
            print("未选择文件，程序退出。")
            return

        try:
            print(f"正在加载文件: {os.path.basename(data_file)}")
            dataCIRs_all = np.load(data_file)
            print(f"加载成功，数据维度: {dataCIRs_all.shape} (帧数 × 每帧样本数)")
        except Exception as e:
            print("文件加载失败:", e)
            return

        # 初始化绘图
        matplotlib.rcParams['font.sans-serif'] = ['SimHei']
        matplotlib.rcParams['axes.unicode_minus'] = False
        plt.ion()
        figure, ax = plt.subplots(3, 1, figsize=(10, 12))

        # 初始化处理变量
        dataCIRs = np.zeros((1, 30), dtype=complex)
        frameNum = 0
        cfarFlagCounter = 0
        processing_step = 34

        try:
            # 数据处理循环
            for i in range(0, dataCIRs_all.shape[0], processing_step):
                try:
                    t0 = time.time()

                    # 获取当前处理数据块
                    chunk = dataCIRs_all[i:i + processing_step, :]
                    if chunk.shape[0] == 0:
                        break

                    # 模拟实时数据更新
                    dataCIRs = np.vstack((dataCIRs, chunk))
                    if dataCIRs.shape[0] > 2048:
                        dataCIRs = dataCIRs[-2048:, :]

                    # 数据处理
                    dataCIRs_main = dataCIRs.T
                    dataCIR_main = chunk.T

                    # 清除旧图
                    for axis in ax:
                        axis.cla()

                    # 时域图
                    dataCIRs_main_average = np.angle(moving_average_2d(dataCIRs_main[:, :], 120, 0))
                    dataCIRs_main_average_plot = dataCIRs_main_average[16,]
                    ax[0].plot(np.abs(dataCIRs_main_average_plot))
                    ax[0].set_title('时域信号')
                    ax[0].set_ylabel('幅值')

                    # FFT图
                    dataCIR_FFT = dataProcessing(dataCIR_main)
                    dataCIR_FFT[:, dataCIR_FFT.shape[1] // 2] = 0
                    ax[1].imshow(np.abs(dataCIR_FFT[1:, :]), origin='lower', aspect='auto')
                    ax[1].set_title('FFT分析')
                    ax[1].set_ylabel('距离')

                    # CFAR检测
                    dataCIR_CFAR = cfar(dataCIR_FFT, 6)
                    cfarFlag = np.sum(dataCIR_CFAR[12:17, :])
                    if cfarFlag > 0:
                        cfarFlagCounter = 50

                    ax[2].imshow(np.abs(dataCIR_CFAR[1:, :]), origin='lower', aspect='auto')
                    ax[2].set_title('CFAR检测结果')
                    ax[2].set_xlabel('多普勒频移')
                    ax[2].set_ylabel('距离')

                    # 更新标题
                    title = f'CPD: 检测到目标!    帧号: {frameNum}' if cfarFlagCounter > 0 else f'CPD: 无目标    帧号: {frameNum}'
                    plt.suptitle(title)
                    cfarFlagCounter = max(cfarFlagCounter - 1, 0)

                    # 动态调整刷新率
                    frame_delay = max(0.05 - (time.time() - t0), 0.001)
                    plt.pause(frame_delay)
                    print(f"处理帧 {frameNum}, 耗时: {time.time() - t0:.3f}s")
                    frameNum += 1

                except KeyboardInterrupt:
                    print("\n正在中断当前帧处理...")
                    break

        except Exception as e:
            print(f"数据处理异常: {str(e)}")

    except KeyboardInterrupt:
        print("\n用户中断程序...")
    finally:
        # 资源清理
        plt.ioff()
        plt.close()
        print("程序已安全退出。")


if __name__ == '__main__':
    main()