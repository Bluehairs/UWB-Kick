import numpy as np


def fft(dataTemp):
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


def dataProcessing(path, num_chirp, threds):
    load_data = np.load(path)
    save_data = []
    for i in range(0, load_data.shape[0], num_chirp):
        temp_data = load_data[i:i+num_chirp, :].T
        fft_data = fft(temp_data)
        max = np.max(abs(fft_data))
        min = np.min(abs(fft_data))
        mean = np.mean(abs(fft_data))
        len, _ = np.where(abs(fft_data).reshape(30 * 34, -1) > mean)
        # print(i, max, min, mean, len.shape[0])
        d = abs(fft_data)
        cfar_data = cfar(fft_data, threds)
        # print(i, np.max(abs(cfar_data)), np.min(abs(cfar_data)))
        save_data.append(cfar_data)


if __name__ == "__main__":
    data_path = r"C:\Users\chengyu.zhou\Desktop\kick sensor\kick sensor algo\dataset/dataCIRs_all.npy"
    num_chirp = 34
    threds = 6
    dataProcessing(data_path, num_chirp, threds)

