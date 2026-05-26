import cv2
import argparse
import numpy as np
import os


def parse_args():
    parser = argparse.ArgumentParser(description="MVCLab - Basic Convolutional")
    parser.add_argument('--lena', type=str, default='lena.bmp', help='the path of lena.bmp')
    parser.add_argument('--show', action='store_true', help='show the images')
    parser.add_argument('--output_dir', type=str, default='.', help='output directory of result images')
    return parser.parse_args()


def expand_padding(image, kernel):
    height, width = image.shape
    k_height, k_width = kernel.shape
    pad_height, pad_width = k_height // 2, k_width // 2
    padded_image = np.zeros((height + 2 * pad_height, width + 2 * pad_width), dtype=np.uint8)
    padded_image[pad_height:pad_height + height, pad_width:pad_width + width] = image
    padded_image[:pad_height, pad_width:pad_width + width] = image[0]
    padded_image[pad_height + height:, pad_width:pad_width + width] = image[-1]
    padded_image[:, :pad_width] = padded_image[:, pad_width:pad_width + 1]
    padded_image[:, pad_width + width:] = padded_image[:, pad_width + width - 1:pad_width + width]
    return padded_image


def erosion(img, kernel):
    height, width = img.shape
    k_height, k_width = len(kernel), len(kernel[0])
    padded_img = expand_padding(img, kernel)
    eroded_img = np.zeros((height, width), dtype=np.uint8)
    for h in range(height):
        for w in range(width):
            all_match = True
            for kh in range(k_height):
                for kw in range(k_width):
                    if kernel[kh][kw] == 1 and padded_img[h + kh][w + kw] != 255:
                        all_match = False
                        break
                if not all_match:
                    break
            if all_match:
                eroded_img[h][w] = 255
    return eroded_img


def opening(img, kernel):
    eroded = erosion(img, kernel)
    opened = dilation(eroded, kernel)
    return opened


def closing(img, kernel):
    dilated = dilation(img, kernel)
    closed = erosion(dilated, kernel)
    return closed


def dilation(img, kernel):
    height, width = img.shape
    k_height, k_width = len(kernel), len(kernel[0])
    padded_img = expand_padding(img, kernel)
    dilated_img = np.zeros((height, width), dtype=np.uint8)
    for h in range(height):
        for w in range(width):
            match = False
            for kh in range(k_height):
                for kw in range(k_width):
                    if kernel[kh][kw] == 1 and padded_img[h + kh][w + kw] == 255:
                        match = True
                        break
                if match:
                    dilated_img[h][w] = 255
    return dilated_img


def nonpad_dilation(img, kernel):
    height, width = img.shape
    k_height, k_width = len(kernel), len(kernel[0])
    result_height, result_width = height - k_height + 1, width - k_width + 1
    dilated_img = np.zeros((result_height, result_width), dtype=np.uint8)
    for h in range(result_height):
        for w in range(result_width):
            match = False
            for kh in range(k_height):
                for kw in range(k_width):
                    if kernel[kh][kw] == 1 and img[h + kh][w + kw] == 255:
                        match = True
                        break
                if match:
                    dilated_img[h][w] = 255
    return dilated_img


def binary_img(img):
    binary_lena = img.copy()
    height, width = binary_lena.shape
    for h in range(height):
        for w in range(width):
            binary_lena[h][w] = 255 if binary_lena[h][w] >= 128 else 0
    return binary_lena


def main():
    img = cv2.imread(args.lena, cv2.IMREAD_GRAYSCALE)
    binary_lena = binary_img(img)
    octogonal_kernel = np.array([
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0]
    ])
    dilated_lena = dilation(binary_lena, octogonal_kernel)
    nonpad_dilated = nonpad_dilation(binary_lena, octogonal_kernel)
    eroded_lena = erosion(binary_lena, octogonal_kernel)
    opened_lena = opening(binary_lena, octogonal_kernel)
    closed_lena = closing(binary_lena, octogonal_kernel)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_binary.bmp'), binary_lena)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_dilated.bmp'), dilated_lena)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_nonpad_dilated.bmp'), nonpad_dilated)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_eroded.bmp'), eroded_lena)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_opened.bmp'), opened_lena)
    cv2.imwrite(os.path.join(args.output_dir, 'lena_closed.bmp'), closed_lena)
    print(f'binary image shape        {binary_lena.shape}')
    print(f'dilated image shape       {dilated_lena.shape}')
    print(f'nonpad_dilated image shape {nonpad_dilated.shape}')
    print(f'eroded image shape        {eroded_lena.shape}')
    print(f'opened image shape        {opened_lena.shape}')
    print(f'closed image shape        {closed_lena.shape}')
    if args.show:
        cv2.imshow('binary', binary_lena)
        cv2.imshow('dilated', dilated_lena)
        cv2.imshow('eroded', eroded_lena)
        cv2.imshow('opened', opened_lena)
        cv2.imshow('closed', closed_lena)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    main()
