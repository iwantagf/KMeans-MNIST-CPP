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

void print_image(std::vector<uint8_t>& image_data, uint32_t num_rows, uint32_t num_cols) {
	for (uint32_t r = 0; r < num_rows; ++r) {
		for (uint32_t c = 0; c < num_cols; ++c) {
			uint32_t pixel = image_data[r * num_cols + c];

			if (pixel > 128) std::cout << "@@";
			else if (pixel > 50) std::cout << "..";
			else std::cout << "  ";

		}
		std::cout << std::endl;
	}

	return;
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>  read_mnist_images(const std::string& filename, std::vector<std::vector<uint8_t>>& images) {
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
std::vector<std::vector<uint32_t>> center;

std::vector<uint32_t> add(std::vector<uint32_t>& a, std::vector<uint8_t>& b) {
	assert(a.size() == b.size());

	std::vector<uint32_t> answer;

	for (size_t i = 0; i < a.size(); ++i)
		answer.push_back(a[i] + b[i]);

	return answer;
}

std::vector<uint32_t> scale(std::vector<uint32_t> a, uint32_t d) {
	assert(d != 0);

	for (size_t i = 0; i < a.size(); ++i)
		a[i] /= d;

	return a;
}

bool not_converge(const std::vector<std::vector<uint32_t>>& a, const std::vector<std::vector<uint32_t>>& b) {
	return a != b;
}

uint64_t squared_dist(std::vector<std::uint32_t>& a, std::vector<std::uint8_t>& b) {
	assert(a.size() == b.size());

	uint64_t ans = 0;
	for (size_t i = 0; i < a.size(); ++i) {
		int64_t diff = static_cast<int64_t>(a[i]) - static_cast<int64_t>(b[i]);
		ans += diff * diff;
	}

	return ans;
}

int main(int argc, char* argv[]) {
	uint32_t magic_number, num_images, num_rows, num_cols;

	std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(filename, images);

	uint32_t total_pixels = num_cols * num_rows;

	std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

	for (int i = 0; i < 10; ++i) {
		std::vector<uint32_t> random_vec(total_pixels);

		for (int j = 0; j < total_pixels; ++j)
			random_vec[j] = rng() % 256;

		center.push_back(random_vec);
	}

	std::vector<std::vector<uint32_t>> new_center = center;
	std::vector<uint32_t> cnt(10, 0);

	uint32_t count = 0;
	do {
		++count;
		for (int i = 0; i < 10; ++i)
			std::fill(new_center[i].begin(), new_center[i].end(), 0);
		std::fill(cnt.begin(), cnt.end(), 0);

		for (int i = 0; i < num_images; ++i) {
			std::vector<uint8_t> img = images[i];
			uint8_t label = 0;
			uint64_t min_dist = squared_dist(center[0], img);

			for (int j = 1; j < 10; ++j) {
				uint64_t sqd = squared_dist(center[j], img);

				if (min_dist > sqd) {
					min_dist = sqd;
					label = j;
				}
			}

			new_center[label] = add(new_center[label], img);
			++cnt[label];
		}

		for (int i = 0; i < 10; ++i)
			if (cnt[i] > 0)
				new_center[i] = scale(new_center[i], cnt[i]);

		std::swap(center, new_center);

		std::cout << "Clustering " << count << "-th epoch\n";
	} while (not_converge(new_center, center));


	for (int i = 0; i < 10; ++i) {
		std::cout << "=========== CENTER " << i << " ==========\n";
		std::vector<uint8_t> d;

		for (int j = 0; j < total_pixels; ++j)
			d.push_back(static_cast<uint8_t>(center[i][j]));
		print_image(d, num_rows, num_cols);

		std::cout << ">>>> END CENTER <<<<\n";
	}
}
