#include <iostream>
#include <fstream>
#include <cstdint>
#include <vector>
#include <string>
#include <tuple>
#include <chrono>
#include <random>
#include <algorithm>
#include <cmath>

constexpr int K = 100;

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
            if (pixel > 0.5) std::cout << "@@";
            else if (pixel > 0.21) std::cout << "..";
            else std::cout << "  ";
        }
        std::cout << "\n";
    }
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> read_mnist_images(const std::string& filename, std::vector<std::vector<double>>& imgs) {
    std::ifstream file(filename, std::ios::binary);
    uint32_t magic_number, num_imgs, rows, cols;

    file.read(reinterpret_cast<char*>(&magic_number), 4);
    file.read(reinterpret_cast<char*>(&num_imgs), 4);
    file.read(reinterpret_cast<char*>(&rows), 4);
    file.read(reinterpret_cast<char*>(&cols), 4);

    magic_number = swap_endian(magic_number);
    num_imgs = swap_endian(num_imgs);
    rows = swap_endian(rows);
    cols = swap_endian(cols);

    uint32_t total_pixels = rows * cols;
    std::vector<uint8_t> image_data(total_pixels);
    
    imgs.resize(num_imgs, std::vector<double>(total_pixels));
    for (uint32_t i = 0; i < num_imgs; ++i) {
        file.read(reinterpret_cast<char*>(image_data.data()), total_pixels);
        for (uint32_t j = 0; j < total_pixels; ++j) {
            imgs[i][j] = image_data[j] / 255.0;
        }
    }
    return {magic_number, num_imgs, rows, cols};
}

void read_labels_file(const std::string& filename, std::vector<int> &lbls) {
    std::ifstream file(filename, std::ios::binary);
    uint32_t magic_number, num_labels;

    file.read(reinterpret_cast<char*>(&magic_number), 4);
    file.read(reinterpret_cast<char*>(&num_labels), 4);

    magic_number = swap_endian(magic_number);
    num_labels = swap_endian(num_labels);

    lbls.resize(num_labels);
    std::vector<uint8_t> label_data(num_labels);
    file.read(reinterpret_cast<char*>(label_data.data()), num_labels);
    for (uint32_t i = 0; i < num_labels; ++i) {
        lbls[i] = label_data[i];
    }
}

const std::string train_img = "train-images.idx3-ubyte";
const std::string train_lb = "train-labels.idx1-ubyte";
const std::string test_img = "t10k-images.idx3-ubyte";
const std::string test_lb = "t10k-labels.idx1-ubyte";

std::vector<std::vector<double>> images;
std::vector<int> labels;
std::vector<std::vector<double>> center;
uint32_t magic_number, num_images, num_rows, num_cols;
int label_center[K];

bool not_converge(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    for (size_t i = 0; i < b.size(); ++i) {
        for (size_t j = 0; j < a[i].size(); ++j) {
            if (fabs(a[i][j] - b[i][j]) > 1e-5) return true;
        }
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

void learning() {
    uint32_t total_pixels = num_rows * num_cols;
    std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

    center.push_back(images[rng() % num_images]);
    std::vector<double> min_dists(num_images, 1e18);

    for (int i = 1; i < K; ++i) {
        double sum_dist = 0;
        for (uint32_t j = 0; j < num_images; ++j) {
            double d = squared_dist(center.back(), images[j]);
            if (d < min_dists[j]) min_dists[j] = d;
            sum_dist += min_dists[j];
        }

        std::uniform_real_distribution<double> dist(0.0, sum_dist);
        double r = dist(rng);
        double cur = 0;
        for (uint32_t j = 0; j < num_images; ++j) {
            cur += min_dists[j];
            if (cur >= r) {
                center.push_back(images[j]);
                break;
            }
        }
    }

    std::vector<std::vector<double>> new_center = center;
    std::vector<uint32_t> cnt(K, 0);
    int epoch = 0;

    while (true) {
        std::cout << "Learning: " << ++epoch << "th epoch\n";
        for (int i = 0; i < K; ++i) {
            std::fill(new_center[i].begin(), new_center[i].end(), 0.0);
        }
        std::fill(cnt.begin(), cnt.end(), 0);

        for (uint32_t i = 0; i < num_images; ++i) {
            const std::vector<double>& img = images[i];
            uint32_t best_c = 0;
            double min_d = squared_dist(center[0], img);

            for (int j = 1; j < K; ++j) {
                double sqd = squared_dist(center[j], img);
                if (sqd < min_d) {
                    min_d = sqd;
                    best_c = j;
                }
            }

            for (uint32_t k = 0; k < total_pixels; ++k) {
                new_center[best_c][k] += img[k];
            }
            ++cnt[best_c];
        }

        for (int i = 0; i < K; ++i) {
            if (cnt[i] > 0) {
                for (uint32_t k = 0; k < total_pixels; ++k) {
                    new_center[i][k] /= cnt[i];
                }
            } else {
                new_center[i] = center[i];
            }
        }

        if (!not_converge(new_center, center) || epoch > 50) {
            center = new_center;
            break;
        }
        center = new_center;
    }

    std::vector<std::vector<int>> cluster_labels(K, std::vector<int>(10, 0));
    for (uint32_t k = 0; k < num_images; ++k) {
        uint32_t best_c = 0;
        double min_d = squared_dist(center[0], images[k]);
        for (int j = 1; j < K; ++j) {
            double sqd = squared_dist(center[j], images[k]);
            if (sqd < min_d) {
                min_d = sqd;
                best_c = j;
            }
        }
        cluster_labels[best_c][labels[k]]++;
    }

    for (int i = 0; i < K; ++i) {
        int best_label = 0;
        for (int c = 1; c < 10; ++c) {
            if (cluster_labels[i][c] > cluster_labels[i][best_label]) {
                best_label = c;
            }
        }
        label_center[i] = best_label;
    }
}

void evaluating() {
    int acc = 0;
    for (uint32_t i = 0; i < num_images; ++i) {
        int pred = 0;
        double min_d = squared_dist(center[0], images[i]);

        for (int c = 1; c < K; ++c) {
            double d = squared_dist(center[c], images[i]);
            if (d < min_d) {
                min_d = d;
                pred = c;
            }
        }

        if (label_center[pred] == labels[i]) {
            ++acc;
        }
    }
    std::cout << "Evaluating accuracy: " << float(acc) / num_images * 100.0f << "%\n";
}

int main() {
    std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(train_img, images);
    read_labels_file(train_lb, labels);

    learning();

    std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(test_img, images);
    read_labels_file(test_lb, labels);
    
    evaluating();
    return 0;
}
