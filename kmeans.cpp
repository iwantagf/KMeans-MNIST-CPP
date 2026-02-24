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
#include <cmath>

uint32_t swap_endian(uint32_t val) {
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

			if (pixel > 0.5f) std::cout << "@@";
			else if (pixel > 0.21f) std::cout << "..";
			else std::cout << "  ";

		}
		std::cout << std::endl;
	}
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> read_mnist_images(const std::string& filename, std::vector<std::vector<double>>& images) {
	std::ifstream file(filename, std::ios::binary);

	if (!file.is_open()) {
		std::cout << "Caught Error when open file" << std::endl;
		exit(EXIT_FAILURE);
	}

	images.clear();

	uint32_t magic_number = 0;
	uint32_t num_images = 0;
	uint32_t num_rows = 0;
	uint32_t num_cols = 0;

	file.read(reinterpret_cast<char*>(&magic_number), 4);
	file.read(reinterpret_cast<char*>(&num_images), 4);
	file.read(reinterpret_cast<char*>(&num_rows), 4);
	file.read(reinterpret_cast<char*>(&num_cols), 4);

	magic_number = swap_endian(magic_number);
	num_images = swap_endian(num_images);
	num_rows = swap_endian(num_rows);
	num_cols = swap_endian(num_cols);

	std::cout << "==== MNIST INFO ====" << std::endl;
	std::cout << "Magic Number: " << magic_number << std::endl;
	std::cout << "Image Quantity: " << num_images << std::endl;
	std::cout << "Image Size: " << num_rows << "x" << num_cols << std::endl;

	uint32_t total_pixels = num_rows * num_cols;
	std::vector<uint8_t> image_data(total_pixels);

	while (file.read(reinterpret_cast<char*>(image_data.data()), total_pixels)) {
		images.emplace_back();
		for (int i = 0; i < total_pixels; ++i)
			images.back().push_back(static_cast<double>(image_data[i]) / 255.0f);
	}

	return std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>(magic_number, num_images, num_rows, num_cols);
}


void read_labels_file(const std::string filename, std::vector<int> &labels) {
	std::ifstream file(filename, std::ios::binary);

	if (!file.is_open()) {
		std::cout << "Caught Error when open file" << std::endl;
		exit(EXIT_FAILURE);
	}

	labels.clear();

	uint32_t magic_number = 0;
	uint32_t num_labels = 0;

	file.read(reinterpret_cast<char*>(&magic_number), 4);
	file.read(reinterpret_cast<char*>(&num_labels), 4);

	magic_number = swap_endian(magic_number);
	num_labels = swap_endian(num_labels);

	std::cout << magic_number << std::endl;
	std::cout << num_labels << std::endl;

	uint8_t label_data;
	while (file.read(reinterpret_cast<char*>(&label_data), 1))
		labels.push_back(static_cast<int>(label_data));
}

const std::string train_img = "train-images.idx3-ubyte";
const std::string train_lb = "train-labels.idx1-ubyte";
const std::string test_img = "t10k-images.idx3-ubyte";
const std::string test_lb = "t10k-labels.idx1-ubyte";

std::vector<std::vector<double>> images;
std::vector<int> labels;
std::vector<std::vector<double>> center;
uint32_t magic_number, num_images, num_rows, num_cols;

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

double squared_dist(const std::vector<double> &a, const std::vector<double> &b) {
	double ans = 0.0;
	for (size_t i = 0; i < a.size(); ++i) {
		double diff = a[i] - b[i];
		ans += diff * diff;
	}
	return ans;
}

int label_center[10];
void learning() {
	int total_pixels = num_rows * num_cols;
	std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

	for (int i = 0; i < 10; ++i) {
		int rand_idx = rng() % num_images;
		center.push_back(images[rand_idx]);
	}

	std::vector<std::vector<double>> new_center = center;
	std::vector<uint32_t> cnt(10, 0);

	int epoch = 0;
	do {
		std::cout << "Learning: " << ++epoch << "th epoch" << std::endl;

		for (int i = 0; i < 10; ++i)
			std::fill(new_center[i].begin(), new_center[i].end(), 0.0);
		std::fill(cnt.begin(), cnt.end(), 0);

		for (uint32_t i = 0; i < num_images; ++i) {
			const std::vector<double>& img = images[i];
			uint8_t label = 0;
			double min_dist = squared_dist(center[0], img);

			for (int j = 1; j < 10; ++j) {
				double sqd = squared_dist(center[j], img);
				if (min_dist > sqd) {
					min_dist = sqd;
					label = j;
				}
			}

			for (uint32_t k = 0; k < total_pixels; ++k)
				new_center[label][k] += img[k];

			++cnt[label];
		}

		for (int i = 0; i < 10; ++i) {
			if (cnt[i] > 0) {
				for (uint32_t k = 0; k < total_pixels; ++k) {
					new_center[i][k] /= static_cast<double>(cnt[i]);
				}
			} else {
				new_center[i] = center[i];
			}
		}

		std::swap(center, new_center);


	} while (not_converge(new_center, center));

	for (int i = 0; i < 10; ++i) {
		std::cout << "=========== CENTER " << i << " ==========\n";
		print_image(center[i], num_rows, num_cols);
		fill(cnt.begin(), cnt.end(), 0);

		for (uint32_t k = 0; k < num_images; ++k) {
			const std::vector<double>& img = images[k];
			uint8_t label = 0;
			double min_dist = squared_dist(center[0], img);

			for (int j = 1; j < 10; ++j) {
				double sqd = squared_dist(center[j], img);
				if (min_dist > sqd) {
					min_dist = sqd;
					label = j;
				}
			}

			if (label == i) {
				++cnt[labels[k]];
			}
		}

		int label_cen = 0;

		for (int c = 1; c < 10; ++c)
			if (cnt[c] > cnt[label_cen])
				label_cen = c;

		label_center[i] = label_cen;

		std::cout << ">>>> END CENTER <<<<\n";
	}
}

void evaluating() {
    int acc = 0;

    for (int i = 0; i < num_images; ++i) {
        int pred = 0;

        for (int c = 1; c < 10; ++c)
            if (squared_dist(center[c], images[i]) < squared_dist(center[pred], images[i]))
                pred = c;

        if (label_center[pred] == labels[i])
            ++acc;
    }

    std::cout << "Evaluating accuracy: " << float(acc) / num_images * 100.0f << std::endl;

}

int main(int argc, char *argv[]) {
	std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(train_img, images);
	read_labels_file(train_lb, labels);

	learning();

	std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(test_img, images);
	read_labels_file(test_lb, labels);
	evaluating();
}
