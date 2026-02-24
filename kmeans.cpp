#include <iostream>
#include <fstream>
#include <cstdint>
#include <vector>
#include <string>
#include <tuple>
#include <chrono>
#include <random>
#include <cassert>
#include <algorithm>

uint32_t swap_edian(uint32_t val) {
	return ((val << 24) & 0xFF000000) |
		   ((val << 8) & 0x00FF0000) |
		   ((val >> 8) & 0x0000FF00) |
		   ((val >> 24) & 0x000000FF);
}

template <typename T>
void print_image(const std::vector<T> &image_data, uint32_t num_rows, uint32_t num_cols) {
	for (uint32_t r = 0; r < num_rows; ++r) {
		for (uint32_t c = 0; c < num_cols; ++c) {
			double pixel = static_cast<double>(image_data[r * num_cols + c]);

			if (pixel > 128.0) std::cout << "@@";
			else if (pixel > 50.0) std::cout << "..";
			else std::cout << "  ";

		}
		std::cout << std::endl;
	}
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> read_mnist_images(const std::string& filename, std::vector<std::vector<uint8_t>>& images) {
	std::ifstream file(filename, std::ios::binary);

	if (!file.is_open()) {
		std::cout << "Caught Error when open file" << std::endl;
		exit(EXIT_FAILURE);
	}

	uint32_t magic_number = 0;
	uint32_t num_images = 0;
	uint32_t num_rows = 0;
	uint32_t num_cols = 0;

	file.read(reinterpret_cast<char*>(&magic_number), 4);
	file.read(reinterpret_cast<char*>(&num_images), 4);
	file.read(reinterpret_cast<char*>(&num_rows), 4);
	file.read(reinterpret_cast<char*>(&num_cols), 4);

	magic_number = swap_edian(magic_number);
	num_images = swap_edian(num_images);
	num_rows = swap_edian(num_rows);
	num_cols = swap_edian(num_cols);

	std::cout << "==== MNIST INFO ====" << std::endl;
	std::cout << "Magic Number: " << magic_number << std::endl;
	std::cout << "Image Quantity: " << num_images << std::endl;
	std::cout << "Image Size: " << num_rows << "x" << num_cols << std::endl;

	uint32_t total_pixels = num_rows * num_cols;
	std::vector<uint8_t> image_data(total_pixels);

	file.read(reinterpret_cast<char*>(image_data.data()), total_pixels);
	images.push_back(image_data);

	std::cout << "First Image Sample:" << std::endl;
	print_image(image_data, num_rows, num_cols);

	while (file.read(reinterpret_cast<char*>(image_data.data()), total_pixels))
		images.push_back(image_data);

	return std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>(magic_number, num_images, num_rows, num_cols);
}

const std::string filename = "t10k-images.idx3-ubyte";
std::vector<std::vector<uint8_t>> images;
std::vector<std::vector<double>> center;

bool not_converge(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        assert(a[i].size() == b[i].size());
        for (size_t j = 0; j < a[i].size(); ++j)
        if (fabs(a[i][j] - b[i][j]) > 1e-5)
            return true;
    }
    return false;
}

double squared_dist(const std::vector<double> &a, const std::vector<uint8_t> &b) {
	double ans = 0.0;
	for (size_t i = 0; i < a.size(); ++i) {
		double diff = a[i] - static_cast<double>(b[i]);
		ans += diff * diff;
	}
	return ans;
}

int main(int argc, char *argv[]) {
	uint32_t magic_number, num_images, num_rows, num_cols;
	std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(filename, images);

	uint32_t total_pixels = num_cols * num_rows;
	std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

	for (int i = 0; i < 10; ++i) {
		std::vector<double> random_vec(total_pixels);
		for (uint32_t j = 0; j < total_pixels; ++j)
			random_vec[j] = static_cast<double>(rng() % 256);
		center.push_back(random_vec);
	}

	std::vector<std::vector<double>> new_center = center;
	std::vector<uint32_t> cnt(10, 0);

	do {
		for (int i = 0; i < 10; ++i)
			std::fill(new_center[i].begin(), new_center[i].end(), 0.0);
		std::fill(cnt.begin(), cnt.end(), 0);

		for (uint32_t i = 0; i < num_images; ++i) {
			const std::vector<uint8_t>& img = images[i];
			uint8_t label = 0;
			double min_dist = squared_dist(center[0], img);

			for (int j = 1; j < 10; ++j) {
				double sqd = squared_dist(center[j], img);
				if (min_dist > sqd) {
					min_dist = sqd;
					label = j;
				}
			}

			for (uint32_t k = 0; k < total_pixels; ++k) {
				new_center[label][k] += static_cast<double>(img[k]);
			}
			++cnt[label];
		}

		for (int i = 0; i < 10; ++i) {
			if (cnt[i] > 0) {
				for (uint32_t k = 0; k < total_pixels; ++k) {
					new_center[i][k] /= static_cast<double>(cnt[i]);
				}
			}
		}

		std::swap(center, new_center);
	} while (not_converge(new_center, center));

	for (int i = 0; i < 10; ++i) {
		std::cout << "=========== CENTER " << i << " ==========\n";
		print_image(center[i], num_rows, num_cols);
		std::cout << ">>>> END CENTER <<<<\n";
	}
}
