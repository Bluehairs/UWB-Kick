import numpy as np
import os
import matplotlib.pyplot as plt
import gif


def draw_fig(feat, image, ax):

    reshape_data = np.reshape(feat, (8, 4))
    weight_range = reshape_data[:, 0]
    weight_doppler = reshape_data[:, 1]
    weight_pos_doppler = reshape_data[:, 2]
    weight_neg_doppler = reshape_data[:, 3]

    ax[0, 0].cla()
    ax[0, 1].cla()
    ax[1, 0].cla()
    ax[1, 1].cla()

    ax[0, 0].plot(weight_doppler)
    ax[0, 0].set_xlabel('frame')
    ax[0, 0].set_ylabel('weighted_doppler')

    # ax[0, 1].plot(weight_neg_doppler)
    # ax[0, 1].set_xlabel('frame')
    # ax[0, 1].set_ylabel('weighted_neg_doppler')
    #
    # ax[0, 2].plot(weight_pos_doppler)
    # ax[0, 2].set_xlabel('frame')
    # ax[0, 2].set_ylabel('weighted_pos_doppler')
    #
    # ax[1, 0].plot(weight_range)
    # ax[1, 0].set_xlabel('frame')
    # ax[1, 0].set_ylabel('weighted_range')

    ax[1, 1].imshow(image, origin='lower', aspect='auto')

    plt.pause(0.01)





@gif.frame
def plot(frame_list, fft_list, cfar_list, average_list, counter, label, period):
    fig, ax = plt.subplots(2, 2)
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

    plt.suptitle('frame:{} chirp:{}-{} kick:{}'.format(counter, (counter - 1) * period,
                                                counter * period,
                                                label))
def doppler_fft(temp_data):
    fft_data = np.fft.fftshift(np.fft.fft(temp_data, axis=1), axes=1)
    return np.abs(fft_data)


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
    print('top_k_value')
    print(top_k_value)
    print('top_k_index')
    print(top_k_index)
    return top_k_value, top_k_index


def data_clip(input_data, doppler_bin, range_bin):
    range_clip_data = input_data[range_bin[0]:range_bin[1]]  #[10,13] (range_bin[0], range_bin[1])
    left_data = range_clip_data[:, 0:doppler_bin[1]]
    right_data = range_clip_data[:, doppler_bin[1]:]
    # print(*input_data)
    print('doppler_bin')
    print(doppler_bin)
    print('range_bin')
    print(range_bin)
    print('range_clip_data')
    print(np.shape(range_clip_data))
    print(np.shape(left_data))
    print(np.shape(right_data))
    # for i in range(0,np.shape(range_clip_data[0])):
    #     print(range_clip_data[i])
    # print('left_data')
    # for i in range(0,np.shape(left_data[0])):
    #     print(left_data[i])
    # print('right_data')
    # for i in range(0,np.shape(right_data[0])):
    #     print(right_data[i])
    return [left_data, right_data]


if __name__ == "__main__":
    root_path = r"C:\Users\chengyu.zhou\Desktop\kick sensor\kick sensor algo\dataset\1205"
    data_name = r"1205.npy"
    npy_data = np.load(root_path + "/" + data_name)
    num_chirp = 34
    doppler_bin = [4, 17]
    range_bin = [10, 13]
    top_k = 50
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
    string_info = "较慢正踢03_" + str(start_chirp) + "_" + str(end_chirp) + "_"
    x_list = []
    for i in range(0, npy_data.shape[0], num_chirp):
        if i+num_chirp <= npy_data.shape[0]:
            complex_data = npy_data[i:i+num_chirp, :].T
            fft_data = doppler_fft(complex_data)
            clip_data = data_clip(fft_data, doppler_bin, range_bin)
            top_k_value, top_k_index = get_object_points(clip_data, top_k, doppler_bin)
            feature = get_wighted_feature(top_k_value, top_k_index, range_res, doppler_res)
            feature_list.append(feature)

    data = np.concatenate([feature_list], axis=0)

    x = np.arange(start_frame, end_frame)
    weighted_range = data[start_frame:end_frame, 0]
    weighted_doppler = data[start_frame:end_frame, 1]
    weighted_pos_doppler = data[start_frame:end_frame, 2]
    weighted_neg_doppler = data[start_frame:end_frame, 3]

    for i in range(start_frame, end_frame):
        x_list.append(i)

    fig = plt.subplots(figsize=(30, 20), dpi=300)

    plt.plot(x, weighted_range, 'b*--', alpha=0.5, linewidth=1, label='weighted range')
    # plt.xlim(start_frame, end_frame)
    # plt.xticks(x_list)
    plt.xlabel('frame')
    plt.ylabel('weighted range')
    plt.savefig(root_path + "/" + string_info + "weighted_range.png")
    plt.clf()

    plt.plot(x, weighted_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted range')
    plt.xlim(start_frame, end_frame)
    plt.xticks(x_list)
    plt.xlabel('frame')
    plt.ylabel('weighted doppler')
    plt.savefig(root_path + "/" + string_info + "weighted_doppler.png")
    plt.clf()

    plt.plot(x, weighted_pos_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted doppler')
    plt.xlabel('frame')
    plt.ylabel('weighted pos doppler')
    plt.savefig(root_path + "/" + string_info + "weighted_pos_doppler.png")
    plt.clf()

    plt.plot(x, weighted_neg_doppler, 'b*--', alpha=0.5, linewidth=1, label='weighted neg doppler ')
    plt.xlabel('frame')
    plt.ylabel('weighted neg doppler')
    plt.savefig(root_path + "/" + string_info + "weighted_neg_doppler.png")
    plt.clf()







