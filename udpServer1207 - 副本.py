import time

import gif
import numpy as np
import socket
import matplotlib.pyplot as plt
import matplotlib
import threading
import cv2
import keyboard
from matplotlib.backends.backend_agg import FigureCanvasAgg
from figure_all import *


def dataProcessing(dataTemp):
    dataFFT = np.fft.fftshift(np.fft.fft(dataTemp, axis=1), axes=1)
    return dataFFT

def cfar(data, Thres):
    data = np.abs(data)
    GataCell = 1
    RefCell = 8
    Acell = GataCell + RefCell
    cfarRanMat = np.zeros(np.shape(data))
    cfarDopMat = np.zeros(np.shape(data))
    dopNum = np.shape(data)[1]
    rangeNum = np.shape(data)[0]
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
            if cut / Ref >= Thres:
                cfarRanMat[jj][ii] = 1
    for ii in range(rangeNum):
        Thres = 10
        GataCell = 1
        RefCell = 8
        Acell = GataCell + RefCell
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
            if cut / Ref >= Thres:
                cfarDopMat[ii][jj] = 1
    cfarMat = np.multiply(cfarRanMat, cfarDopMat)

    return cfarMat


# 接收数据的线程函数
def receive_data():
    global dataT1
    global dataCIRs_all
    global dataCIR
    global bufferID
    global dataFrame
    global frameCounter
    global video_ret_list
    global video_frame_list
    dataFrame = 0
    data_list = []
    feature_list = []
    counter = 0

    while True:
        t0 = time.time()
        canData, address = udp_socket.recvfrom(4088)
        bufferID = np.frombuffer(canData[0:4], dtype=np.uint32)
        bufferID = np.remainder(bufferID[0] - 1, 1020)
        data = np.frombuffer(canData[4:], dtype=np.int16)
        dataI = data[0::2]
        dataQ = data[1::2]
        dataCIR_t = dataI + 1j * dataQ
        dataCIR = np.append(dataT1[0:bufferID], dataCIR_t[0:1020 - bufferID])
        dataCIR = np.reshape(dataCIR, (-1, 30))
        dataT1[0:(bufferID + 1)] = dataCIR_t[-1 - bufferID:]
        dataCIRs_all = np.vstack((dataCIRs_all, dataCIR))
        dataFrame = dataFrame + np.shape(dataCIR)[0]
        frameCounter += 1
        video_ret, video_frame = cap.read()
        video_ret_list.append(video_ret)
        video_frame_list.append(video_frame)

        data_list.append(dataCIR)
        if len(data_list) == 8:
            cir_data = np.concatenate(data_list, axis=0)
            for i in range(0, cir_data.shape[0], num_chirp):
                if i + num_chirp <= cir_data.shape[0]:
                    complex_data = cir_data[i:i + num_chirp, :].T
                    fft_data = doppler_fft(complex_data)
                    clip_data = data_clip(fft_data, doppler_bin, range_bin)
                    top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
                    feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
                    feature_list.append(feature)
                if len(feature_list) == num_period:
                    counter += 1
                    input_data = np.concatenate(feature_list, axis=-1)
                    first_output = np.matmul(input_data.reshape(1, 32), layer1_weights) + layer1_bias
                    idx = np.where(first_output <= 0)
                    first_output[idx] = first_output[idx] * 0.01
                    second_output = np.matmul(first_output, layer2_weights) + layer2_bias
                    pre_label = np.argmax(second_output, axis=-1)
                    # idx = np.where(second_output <= 0)
                    # second_output[idx] = second_output[idx] * 0.01
                    # third_output = np.matmul(second_output, layer3_weights) + layer3_bias
                    # pre_label = np.argmax(third_output, axis=-1)
                    print('chirp:{}-{} kick:{}'.format((counter - 1) * num_chirp * num_period,
                                                       counter * num_chirp * num_period,
                                                       pre_label))
                    feature_list = []


        t1 = time.time()

        print(frameCounter, t1 - t0, dataCIRs_all.shape, dataCIR.shape)





# 处理键盘输入的线程函数
def handle_keyboard_input(frame_list, fft_list, cfar_list, average_list):
    global dataCIRs_all
    # 打开文件用于写入二进制数据
    print("Saved!")
    np.save('1207_inline_test.npy', dataCIRs_all)
    top_k = 10
    weights_path = r"D:\ZCY\脚踢算法\pyqt\weights\150nodes\{}\array".format(top_k)
    npy_data = dataCIRs_all
    num_chirp = 34
    doppler_bin = [4, 17]
    range_bin = [10, 13]
    range_res = 0.3
    doppler_res = 0.137
    num_period = 8
    feature_list = []
    period_chirp = num_chirp * num_period
    counter = 0
    frames = []

    # layer1_weights = np.loadtxt('{}/model_0_weight.txt'.format(weights_path), delimiter=',', dtype=np.float32)
    # layer1_bias = np.loadtxt('{}/model_0_bias.txt'.format(weights_path), dtype=np.float32)
    # layer2_weights = np.loadtxt('{}/model_2_weight.txt'.format(weights_path), delimiter=',', dtype=np.float32)
    # layer2_bias = np.loadtxt('{}/model_2_bias.txt'.format(weights_path), dtype=np.float32)
    # layer3_weights = np.loadtxt('{}/model_4_weight.txt'.format(weights_path), delimiter=',', dtype=np.float32)
    # layer3_bias = np.loadtxt('{}/model_4_bias.txt'.format(weights_path), dtype=np.float32)
    layer1_weights = np.loadtxt('{}/model_0_weight.txt'.format(weights_path), delimiter=',', dtype=np.float32)
    layer1_bias = np.loadtxt('{}/model_0_bias.txt'.format(weights_path), dtype=np.float32)
    layer2_weights = np.loadtxt('{}/model_2_weight.txt'.format(weights_path), delimiter=',', dtype=np.float32)
    layer2_bias = np.loadtxt('{}/model_2_bias.txt'.format(weights_path), dtype=np.float32)

    plt.ion()
    figure, ax = plt.subplots(2, 2)

    for i in range(0, npy_data.shape[0], num_chirp):
        if i+num_chirp <= npy_data.shape[0]:
            complex_data = npy_data[i:i+num_chirp, :].T
            fft_data = doppler_fft(complex_data)
            clip_data = data_clip(fft_data, doppler_bin, range_bin)
            top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
            feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
            feature_list.append(feature)
        if len(feature_list) == num_period:
            counter += 1
            input_data = np.concatenate(feature_list, axis=-1)
            first_output = np.matmul(input_data.reshape(1, 32), layer1_weights) + layer1_bias
            idx = np.where(first_output <= 0)
            first_output[idx] = first_output[idx] * 0.01
            second_output = np.matmul(first_output, layer2_weights) + layer2_bias
            pre_label = np.argmax(second_output, axis=-1)
            # idx = np.where(second_output <= 0)
            # second_output[idx] = second_output[idx] * 0.01
            # third_output = np.matmul(second_output, layer3_weights) + layer3_bias
            # pre_label = np.argmax(third_output, axis=-1)
            # print('chirp:{}-{} kick:{}'.format((counter - 1) * period_chirp,
            #                                    counter * period_chirp,
            #                                    pre_label))

            ax[1, 1].imshow(frame_list[counter])

            ax[0, 0].plot(average_list[counter])
            ax[0, 0].set_title('时域')
            ax[0, 0].set_xlabel('')
            ax[0, 0].set_ylabel('Angle')

            ax[0, 1].imshow(fft_list[counter], origin='lower', aspect='auto')
            ax[0, 1].set_title('FFT')
            ax[0, 1].set_xlabel('fs')
            ax[0, 1].set_ylabel('range')

            ax[1, 0].imshow(cfar_list[counter], origin='lower', aspect='auto')
            ax[1, 0].set_title('CFAR')
            ax[1, 0].set_xlabel('fs')
            ax[1, 0].set_ylabel('range')

            plt.suptitle('frame:{} chirp:{}-{} kick:{}'.format(counter, (counter - 1) * num_chirp*num_period,
                                               counter * num_chirp*num_period,
                                               pre_label))
            plt.pause(0.01)
            # time.sleep(0.5)
            frame_gif = plot(frame_list, fft_list, cfar_list, average_list, counter, pre_label, period_chirp)
            frames.append(frame_gif)
            feature_list = []
    gif.save(frames, "demo.gif", duration=0.5, unit='s')


if __name__ == '__main__':
    ip = '192.168.100.243'
    # ip = '127.0.0.1'
    port = 8888
    # 初始化socket，设置为监听状态
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    local_address = ('', 8888)
    udp_socket.bind(local_address)

    # 初始化摄像头
    cap = cv2.VideoCapture(0)
    # plt初始化
    plt.ion()
    figure, ax = plt.subplots(2, 2)

    # 视频录制设置
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    # writer = cv2.VideoWriter('output.avi', fourcc, 20.0, (960, 720))

    # 创建接收数据的线程
    receive_thread = threading.Thread(target=receive_data)
    # keyboard_thread = threading.Thread(target=handle_keyboard_input, args=(file_path,))

    global dataT1
    global dataCIRs_all
    global bufferID
    global dataFrame
    global frameCounter
    global video_ret_list
    global video_frame_list

    video_ret_list = []
    video_frame_list = []
    video_ret_list.append(None)
    video_frame_list.append(None)

    dataFrame = 0
    frameCounter = 0
    bufferID = 0
    dataT1 = np.zeros((1020), dtype=complex)
    dataCIRs_all = np.zeros((1, 30), dtype=complex)
    dataCIR = np.zeros((34, 30), dtype=complex)
    oldId = 0
    cfarFlagCounter = 0
    cpdFlag = 0
    frameNum = 0

    input_data = []
    counter = 0

    frame_list = []
    average_list = []
    fft_list = []
    cfar_list = []

    # 设置中文字体
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或其他支持中文的字体
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号'-'显示为方块的问题

    # 启动线程
    receive_thread.start()
    # keyboard_thread.start()
    ret, frame = cap.read()
    video_ret_list.append(ret)
    video_frame_list.append(frame)

    # while True:
    #     # 读取CIR数据
    #     if keyboard.is_pressed('s'):
    #         break
    #     t0 = time.time()
    #     if (oldId != bufferID or oldId + 1 == bufferID) or counter == 0:
    #         print(counter, oldId)
    #         counter += 1
    #         dataCIR_main = dataCIR.T
    #         oldId = bufferID
    #         frameNum = frameNum + 1
    #
    #         ax[0, 0].cla()
    #         ax[0, 1].cla()
    #         ax[1, 0].cla()
    #         ax[1, 1].cla()
    #
    #         if ret:
    #             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #             ax[1, 1].imshow(frame)
    #             frame_list.append(frame)
    #         ret, frame = cap.read()
    #
    #         ax[0, 0].plot()
    #         ax[0, 0].set_title('时域')
    #         ax[0, 0].set_xlabel('')
    #         ax[0, 0].set_ylabel('Angle')
    #
    #         dataCIR_FFT = dataProcessing((dataCIR_main))
    #         dataCIR_FFT[:, np.int16(np.floor((np.shape(dataCIR_FFT)[1]) / 2))] = 0
    #         fft_list.append(np.abs(dataCIR_FFT[1:, :]))
    #         ax[0, 1].imshow(np.abs(dataCIR_FFT[1:, :]), origin='lower', aspect='auto')
    #         ax[0, 1].set_title('FFT')
    #         ax[0, 1].set_xlabel('fs')
    #         ax[0, 1].set_ylabel('range')
    #         dataCIR_CFAR = cfar(dataCIR_FFT, 6)
    #         cfarFlag = np.sum(dataCIR_CFAR[12:17, :])
    #
    #         cfar_list.append(np.abs(dataCIR_CFAR[1:, :]))
    #         ax[1, 0].imshow(np.abs(dataCIR_CFAR[1:, :]), origin='lower', aspect='auto')
    #         ax[1, 0].set_title('CFAR')
    #         ax[1, 0].set_xlabel('fs')
    #         ax[1, 0].set_ylabel('range')
    #
    #         plt.suptitle('Frame:' + str(frameNum) + '    dataFrame:' + str(dataFrame))
    #
    #         ax[1, 0].set_xlabel('多普勒')
    #         ax[1, 0].set_ylabel('距离')
    #
    #         # print(frameNum, dataCIRs_all.shape)
    #         t1 = time.time()
    #         # print(t1 - t0)
    #         plt.pause(0.01)
    #
    # handle_keyboard_input(frame_list, fft_list, cfar_list, average_list)









