import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    # Your code here
    padded = np.pad(input_matrix, padding, mode='constant')

    out_H = (input_height + 2 * padding - kernel_height) // stride + 1
    out_W = (input_width + 2 * padding - kernel_width) // stride + 1

    output_matrix = np.zeros((out_H, out_W), dtype=float)

    for i in range(out_H):
        for j in range(out_W):
            row = i * stride
            col = j * stride

            region = padded[row:row + kernel_height, col:col + kernel_width]

            output_matrix[i, j] = np.sum(region * kernel)
    
    return output_matrix
