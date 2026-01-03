import numpy as np
import os
from figure_all import *

if __name__ == "__main__":
    root_path = r"D:\Project\python\kick\脚踢算法\data"
    top_k = 15
    weights_path = r"D:\Project\python\kick\脚踢算法\pyqt\weights\150nodes\{}\array".format(top_k)
    data_name = r"1207_for_test.npy"
    data_path = root_path + "/" + data_name
    npy_data = np.load(data_path)
    num_chirp = 34
    doppler_bin = [4, 17]
    range_bin = [10, 13]#0.15m-0.45m

    range_res = 0.3
    doppler_res = 0.137
    num_period = 8
    feature_list = []
    start_chirp = 35
    end_chirp = start_chirp + num_period * num_chirp
    # start_frame = start_chirp // 34 - 1
    # end_frame = end_chirp // 34 - 1
    start_frame = 200
    end_frame = 480
    period_chirp = num_chirp * num_period
    string_info = "较慢正踢03_" + str(start_chirp) + "_" + str(end_chirp) + "_"
    x_list = []
    counter = 0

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
            print('chirp:{}-{} kick:{}'.format((counter - 1) * num_chirp*num_period,
                                               counter*num_chirp*num_period,
                                               pre_label))
            feature_list = []