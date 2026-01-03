import numpy as np
import os
import matplotlib.pyplot as plt


def doppler_fft(temp_data):
    fft_data = np.fft.fftshift(np.fft.fft(temp_data, axis=1), axes=1)
    return np.abs(fft_data)


def cfar(data, threshold):
    data = np.abs(data)
    gate_cell = 1
    ref_cell = 8
    cell = gate_cell + ref_cell
    cfar_ran_mat = np.zeros(np.shape(data))
    cfar_dop_mat = np.zeros(np.shape(data))
    dop_num = np.shape(data)[1]
    range_num = np.shape(data)[0]
    for ii in range(dop_num):
        data_range = data[:, ii]
        data_range2 = np.hstack((data_range[cell:0:-1], data_range, data_range[-2:-2 - cell:-1]))
        for jj in range(range_num):
            cut = data_range[jj]
            data_temp1 = data_range2[jj:jj + ref_cell + 1]
            data_temp2 = data_range2[jj + cell + gate_cell + 1:jj + cell * 2 + 1]
            tmp1 = np.sort(data_temp1)
            tmp2 = np.sort(data_temp2)
            idx = int(ref_cell / 2)
            ref = np.min((tmp1[idx], tmp2[idx]))
            if cut / ref >= threshold:
                cfar_ran_mat[jj][ii] = 1
    for ii in range(range_num):
        threshold = 10
        gate_cell = 1
        ref_cell = 8
        cell = gate_cell + ref_cell
        data_dop = data[ii, :]
        data_dop2 = np.hstack((data_dop[-cell:], data_dop, data_dop[0:cell]))
        for jj in range(dop_num):
            cut = data_dop[jj]
            data_temp1 = data_dop2[jj:jj + ref_cell + 1]
            data_temp2 = data_dop2[jj + cell + gate_cell + 1:jj + cell * 2 + 1]
            tmp1 = np.sort(data_temp1)
            tmp2 = np.sort(data_temp2)
            idx = int(ref_cell / 2)
            ref = np.min((tmp1[idx], tmp2[idx]))
            if cut / ref >= threshold:
                cfar_dop_mat[ii][jj] = 1
    cfar_mat = np.multiply(cfar_ran_mat, cfar_dop_mat)
    return cfar_mat


def data_processing(temp_data, chirp_threshold, doppler_bin, rang_bin, top_k, range_res, doppler_res):
    feature = []
    for i in range(0, temp_data.shape[0], chirp_threshold):
        fft_data = doppler_fft(temp_data[i:i+chirp_threshold].T)
        clip_data = data_clip(fft_data, doppler_bin, rang_bin)
        top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
        period_feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
        feature.append(period_feature)

    return np.concatenate(feature, axis=-1)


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


def data_clip(input_data, doppler_bin, range_bin):
    range_clip_data = input_data[range_bin[0]:range_bin[1]]  # (range_bin[0], range_bin[1])
    left_data = range_clip_data[:, 0:doppler_bin[1]]
    right_data = range_clip_data[:, doppler_bin[1]:]
    return [left_data, right_data]


def draw_figure(data, out_path, start_frame, end_frame, id, period, top_k):
    out_path = out_path + "/figure_" + str(top_k) 
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    string_info = str(start_frame) + "_" + str(end_frame) + "_" + str(id) + "_"
    x = np.arange(period)
    weighted_range = data[0::4]
    weighted_doppler = data[1::4]
    weighted_pos_doppler = data[2::4]
    weighted_neg_doppler = data[3::4]

    plt.plot(x, weighted_range, 'b*--', alpha=0.5, linewidth=1, label='weighted range')
    plt.xlabel('frame')
    plt.ylabel('weighted range')
    plt.savefig(out_path + "/" + string_info + "weighted_range.png")
    plt.clf()

    plt.plot(x, weighted_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted range')
    plt.xlabel('frame')
    plt.ylabel('weighted doppler')
    plt.savefig(out_path + "/" + string_info + "weighted_doppler.png")
    plt.clf()

    plt.plot(x, weighted_pos_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted doppler')
    plt.xlabel('frame')
    plt.ylabel('weighted pos doppler ')
    plt.savefig(out_path + "/" + string_info + "weighted_pos_doppler.png")
    plt.clf()

    plt.plot(x, weighted_neg_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted neg doppler ')
    plt.xlabel('frame')
    plt.ylabel('weighted neg doppler ')
    plt.savefig(out_path + "/" + string_info + "weighted_neg_doppler.png")
    plt.clf()


    







