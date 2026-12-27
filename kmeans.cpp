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
#include <cstdlib>
#include <omp.h>

constexpr int K = 800;
constexpr int MAX_EPOCHS = 500;

uint32_t swap_endian(uint32_t val) {
    return ((val << 24) & 0xFF000000) |
           ((val << 8)  & 0x00FF0000) |
           ((val >> 8)  & 0x0000FF00) |
           ((val >> 24) & 0x000000FF);
}

// Đọc ảnh vào mảng 1 chiều liên tiếp (flattened) để tối ưu cache & SIMD
std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>
read_mnist_images(const std::string& filename, std::vector<float>& imgs) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open image file: " << filename << "\n";
        std::exit(1);
    }

    uint32_t magic_number = 0, num_imgs = 0, rows = 0, cols = 0;
    file.read(reinterpret_cast<char*>(&magic_number), 4);
    file.read(reinterpret_cast<char*>(&num_imgs), 4);
    file.read(reinterpret_cast<char*>(&rows), 4);
    file.read(reinterpret_cast<char*>(&cols), 4);

    magic_number = swap_endian(magic_number);
    num_imgs     = swap_endian(num_imgs);
    rows         = swap_endian(rows);
    cols         = swap_endian(cols);

    if (magic_number != 2051) {
        std::cerr << "Error: Invalid MNIST image magic number (" << magic_number << ")\n";
        std::exit(1);
    }

    size_t total_size = static_cast<size_t>(num_imgs) * rows * cols;
    std::vector<uint8_t> raw(total_size);
    file.read(reinterpret_cast<char*>(raw.data()), total_size);

    imgs.resize(total_size);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(total_size); ++i) {
        imgs[i] = raw[i] * (1.0f / 255.0f);
    }

    return {magic_number, num_imgs, rows, cols};
}

void read_labels_file(const std::string& filename, std::vector<int>& lbls) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open label file: " << filename << "\n";
        std::exit(1);
    }

    uint32_t magic_number = 0, num_labels = 0;
    file.read(reinterpret_cast<char*>(&magic_number), 4);
    file.read(reinterpret_cast<char*>(&num_labels), 4);

    magic_number = swap_endian(magic_number);
    num_labels   = swap_endian(num_labels);

    if (magic_number != 2049) {
        std::cerr << "Error: Invalid MNIST label magic number (" << magic_number << ")\n";
        std::exit(1);
    }

    lbls.resize(num_labels);
    std::vector<uint8_t> label_data(num_labels);
    file.read(reinterpret_cast<char*>(label_data.data()), num_labels);
    for (uint32_t i = 0; i < num_labels; ++i) {
        lbls[i] = label_data[i];
    }
}

const std::string train_img = "train-images.idx3-ubyte";
const std::string train_lb  = "train-labels.idx1-ubyte";
const std::string test_img  = "t10k-images.idx3-ubyte";
const std::string test_lb   = "t10k-labels.idx1-ubyte";

std::vector<float> images;   // kích thước: num_images * total_pixels
std::vector<int> labels;
std::vector<float> center;   // kích thước: K * total_pixels
uint32_t magic_number, num_images, num_rows, num_cols;
int label_center[K];

// Vòng lặp không rẽ nhánh giúp trình biên dịch tự động hóa bằng AVX/SSE
inline float squared_dist(const float* a, const float* b, int dim) {
    float ans = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        ans += diff * diff;
    }
    return ans;
}

void learning() {
    if (num_images == 0) return;

    const int N = static_cast<int>(num_images);
    const int D = static_cast<int>(num_rows * num_cols);

    std::mt19937 rng(static_cast<uint32_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()
    ));
    std::uniform_int_distribution<int> idx_dist(0, N - 1);

    // 1. Khởi tạo K-Means++ song song
    center.assign(static_cast<size_t>(K) * D, 0.0f);
    int first_idx = idx_dist(rng);
    std::copy_n(&images[static_cast<size_t>(first_idx) * D], D, &center[0]);

    std::vector<float> min_dists(N, 1e18f);

    for (int c = 1; c < K; ++c) {
        const float* last_center = &center[static_cast<size_t>(c - 1) * D];
        double sum_dist = 0.0;

        #pragma omp parallel for reduction(+:sum_dist) schedule(static)
        for (int j = 0; j < N; ++j) {
            float d = squared_dist(last_center, &images[static_cast<size_t>(j) * D], D);
            if (d < min_dists[j]) min_dists[j] = d;
            sum_dist += min_dists[j];
        }

        int chosen = idx_dist(rng);
        if (sum_dist > 0.0) {
            std::uniform_real_distribution<double> dist(0.0, sum_dist);
            double r = dist(rng);
            double cur = 0.0;
            chosen = N - 1;
            for (int j = 0; j < N; ++j) {
                cur += min_dists[j];
                if (cur >= r) {
                    chosen = j;
                    break;
                }
            }
        }
        std::copy_n(&images[static_cast<size_t>(chosen) * D], D, &center[static_cast<size_t>(c) * D]);
    }

    // 2. Vòng lặp huấn luyện K-Means song song
    std::vector<float> new_center(static_cast<size_t>(K) * D, 0.0f);
    std::vector<int> cnt(K, 0);
    std::vector<int> assignment(N, -1);

    for (int epoch = 1; epoch <= MAX_EPOCHS; ++epoch) {
        std::fill(new_center.begin(), new_center.end(), 0.0f);
        std::fill(cnt.begin(), cnt.end(), 0);
        int changed = 0;
        double sse = 0.0;

        #pragma omp parallel reduction(+:changed, sse)
        {
            // Bộ đệm cục bộ cho từng luồng để tránh ghi tranh chấp
            std::vector<float> local_center(static_cast<size_t>(K) * D, 0.0f);
            std::vector<int> local_cnt(K, 0);

            #pragma omp for schedule(static)
            for (int i = 0; i < N; ++i) {
                const float* img = &images[static_cast<size_t>(i) * D];
                int best_c = 0;
                float min_d = squared_dist(&center[0], img, D);

                for (int c = 1; c < K; ++c) {
                    float d = squared_dist(&center[static_cast<size_t>(c) * D], img, D);
                    if (d < min_d) {
                        min_d = d;
                        best_c = c;
                    }
                }

                if (assignment[i] != best_c) {
                    assignment[i] = best_c;
                    ++changed;
                }
                sse += min_d;

                float* dst = &local_center[static_cast<size_t>(best_c) * D];
                for (int k = 0; k < D; ++k) {
                    dst[k] += img[k];
                }
                ++local_cnt[best_c];
            }

            // Gộp kết quả từ từng luồng vào biến toàn cục
            #pragma omp critical
            {
                for (size_t idx = 0; idx < local_center.size(); ++idx) {
                    new_center[idx] += local_center[idx];
                }
                for (int c = 0; c < K; ++c) {
                    cnt[c] += local_cnt[c];
                }
            }
        }

        // Cập nhật tọa độ tâm mới
        for (int c = 0; c < K; ++c) {
            float* dst = &new_center[static_cast<size_t>(c) * D];
            if (cnt[c] > 0) {
                float inv_cnt = 1.0f / cnt[c];
                for (int k = 0; k < D; ++k) {
                    dst[k] *= inv_cnt;
                }
            } else {
                int r_idx = idx_dist(rng);
                std::copy_n(&images[static_cast<size_t>(r_idx) * D], D, dst);
            }
        }

        center.swap(new_center);

        std::cout << "Epoch " << epoch
                  << " | Changed: " << changed << " (" << (100.0f * changed / N) << "%)"
                  << " | SSE: " << sse << "\n";

        if (changed < N * 1e-7) {
            std::cout << "Converged early at epoch " << epoch << "!\n";
            break;
        }
    }

    // 3. Gán nhãn đa số cho từng cụm (song song)
    int cluster_labels[K][10] = {};

    #pragma omp parallel
    {
        int local_labels[K][10] = {};

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            const float* img = &images[static_cast<size_t>(i) * D];
            int best_c = 0;
            float min_d = squared_dist(&center[0], img, D);
            for (int c = 1; c < K; ++c) {
                float d = squared_dist(&center[static_cast<size_t>(c) * D], img, D);
                if (d < min_d) {
                    min_d = d;
                    best_c = c;
                }
            }
            local_labels[best_c][labels[i]]++;
        }

        #pragma omp critical
        {
            for (int c = 0; c < K; ++c) {
                for (int l = 0; l < 10; ++l) {
                    cluster_labels[c][l] += local_labels[c][l];
                }
            }
        }
    }

    for (int c = 0; c < K; ++c) {
        int best_label = 0;
        for (int l = 1; l < 10; ++l) {
            if (cluster_labels[c][l] > cluster_labels[c][best_label]) {
                best_label = l;
            }
        }
        label_center[c] = best_label;
    }
}

void evaluating() {
    if (num_images == 0) return;

    const int N = static_cast<int>(num_images);
    const int D = static_cast<int>(num_rows * num_cols);
    int acc = 0;

    #pragma omp parallel for reduction(+:acc) schedule(static)
    for (int i = 0; i < N; ++i) {
        const float* img = &images[static_cast<size_t>(i) * D];
        int pred = 0;
        float min_d = squared_dist(&center[0], img, D);

        for (int c = 1; c < K; ++c) {
            float d = squared_dist(&center[static_cast<size_t>(c) * D], img, D);
            if (d < min_d) {
                min_d = d;
                pred = c;
            }
        }

        if (label_center[pred] == labels[i]) {
            ++acc;
        }
    }

    std::cout << "Evaluating accuracy: " << (100.0f * acc / N) << "%\n";
}

int main() {
    std::cout << "OpenMP threads available: " << omp_get_max_threads() << "\n";

    auto t0 = std::chrono::steady_clock::now();

    std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(train_img, images);
    read_labels_file(train_lb, labels);
    if (labels.size() != num_images) {
        std::cerr << "Error: Train images and labels count mismatch!\n";
        return 1;
    }

    learning();

    std::tie(magic_number, num_images, num_rows, num_cols) = read_mnist_images(test_img, images);
    read_labels_file(test_lb, labels);
    if (labels.size() != num_images) {
        std::cerr << "Error: Test images and labels count mismatch!\n";
        return 1;
    }

    evaluating();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Total time: " << elapsed << " s\n";
    return 0;
}
