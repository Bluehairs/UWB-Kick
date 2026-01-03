import numpy as np
import os

def doppler_fft(temp_data):
    fft_data = np.fft.fftshift(np.fft.fft(temp_data, axis=1), axes=1)
    return np.abs(fft_data)

def data_clip(input_data, doppler_bin, range_bin):
    range_clip_data = input_data[range_bin[0]:range_bin[1]]  # (range_bin[0], range_bin[1])
    left_data = range_clip_data[:, 0:doppler_bin[1]]
    right_data = range_clip_data[:, doppler_bin[1]:]
    return [left_data, right_data]

def get_object_points(clip_data, top_k, doppler_bin):
    top_k_value = []
    top_k_index = []
    for j in range(0, clip_data[0].shape[0], 1):
        for index, data in enumerate(clip_data):
            if index == 0:
                temp_doppler_bin = [-doppler_bin[0], -doppler_bin[1] - 1]
                step = -1
            else:
                temp_doppler_bin = [doppler_bin[0] - 1, doppler_bin[1]]
                step = 1
            for i in range(temp_doppler_bin[0], temp_doppler_bin[1], step):
                temp_data = data[j][i]
                if i < 0:
                    doppler_index = i
                else:
                    doppler_index = i + 1
                if len(top_k_value) < top_k:
                    top_k_value.append(temp_data)
                    top_k_index.append([j + 1, doppler_index])
                else:
                    if np.min(top_k_value) < temp_data:
                        min_index = np.argsort(top_k_value)[0]
                        top_k_value[min_index] = temp_data
                        top_k_index[min_index] = [j + 1, doppler_index]

    return top_k_value, top_k_index

def get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res):
    weighted_range = 0
    weighted_doppler = 0
    sum_value = 0
    pos_index_value = 0
    neg_index_value = 0
    pos_weighted_doppler = 0
    neg_weighted_doppler = 0
    pos_doppler_counter = 0
    neg_doppler_counter = 0
    for i, index in enumerate(top_k_index):
        sum_value += top_k_value[i]
        weighted_range = index[0] * range_res * top_k_value[i]
        temp_weighted_doppler = index[1] * doppler_res * top_k_value[i]
        weighted_doppler += temp_weighted_doppler
        if index[1] > 0:
            pos_doppler_counter += 1
            pos_index_value += top_k_value[i]
            pos_weighted_doppler += temp_weighted_doppler
        else:
            neg_doppler_counter += 1
            neg_weighted_doppler += temp_weighted_doppler
            neg_index_value += top_k_value[i]

    weighted_range /= sum_value
    weighted_doppler /= sum_value

    if neg_doppler_counter == 0:
        neg_weighted_doppler = 0
    else:
        neg_weighted_doppler /= neg_index_value

    if pos_doppler_counter == 0:
        pos_weighted_doppler = 0
    else:
        pos_weighted_doppler /= pos_index_value

    wighted_feature = np.array([weighted_range,
                                weighted_doppler,
                                pos_weighted_doppler,
                                neg_weighted_doppler])
    return wighted_feature