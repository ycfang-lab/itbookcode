def dct2(block):
return cv2.dct(block.astype(np.float32))


def compress_image_dct(img, quantization_factor):
    height, width, _ = img.shape
    compressed_img = np.zeros_like(img, dtype=np.float32)
    # 分别对 R, G, B 通道进行处理
    for channel in range(3):  # 图像有3个通道（R, G, B）
        for i in range(0, height, 8):
            for j in range(0, width, 8):
                block = img[i:i+8, j:j+8, channel]
                dct_block = dct2(block)
                # 量化
                compressed_img[i:i+8, j:j+8, channel] = \
                    np.round(dct_block/quantization_factor) * \
                    quantization_factor
    return compressed_img

def idct2(block):
    return cv2.idct(block.astype(np.float32))


def decompress_image_dct(compressed_img):
    height, width, _ = compressed_img.shape
    decompressed_img = np.zeros_like(compressed_img,
                                     dtype=np.float32)

    # 分别对 R, G, B 通道进行处理
    for channel in range(3):
        for i in range(0, height, 8):
            for j in range(0, width, 8):
                block = compressed_img[i:i+8, j:j+8,
                                       channel]
                decompressed_img[i:i+8, j:j+8, channel] \
                    = idct2(block)

    return np.clip(decompressed_img, 0,
                   255).astype(np.uint8)

def calculate_distortion(original_img, compressed_img):
    mse = mean_squared_error(original_img, compressed_img)
    psnr = peak_signal_noise_ratio(original_img,
                                   compressed_img)
    return mse, psnr

def calculate_compression_rate(original_size,
                               compressed_size):
    # 计算压缩比
    compression_ratio = original_size / compressed_size
    # 计算压缩率（百分比）
    compression_rate = (1 - compressed_size
                        / original_size) * 100
    return compression_ratio, compression_rate
