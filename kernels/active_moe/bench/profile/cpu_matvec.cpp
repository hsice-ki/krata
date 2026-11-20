// CPU Q4_K matvec over expert-sized tensors, on 1 thread and on all threads of each NUMA node.
//
// Each expert is three matrices: gate and up (512 x 2048) and down (2048 x 512), all Q4_K, 589,824 bytes each.
// The real down projection of this GGUF is Q5_K or Q6_K (about 20% larger); this run uses Q4_K for all three,
// so the byte count per expert is 1.77 MB here, against about 1.9 MB for the real mix.
// The matvec is ggml's own CPU kernel (ggml_get_type_traits_cpu(Q4_K)->vec_dot, AVX2 on this host), fed the
// Q8_K activation that llama.cpp uses.
//
// Tests (each over SETS_PER_NODE expert sets per NUMA node, about 170 MB per node, 3x the 30 MB L3 of one socket):
//   matvec stream    every pass computes all rows of the pool: the weights come from DRAM.
//   read stream      the same pool summed with AVX2 loads: the achievable DRAM read bandwidth for the threads.
//   matvec resident  one matrix (590 KB, L3 resident) computed for RESIDENT_PASSES passes: compute-bound reference.
// Thread counts: 1 thread, 12 threads (one logical CPU per physical core) and 24 threads (all logical CPUs of a
// node), on node 0, node 1, and both nodes (24 and 48 threads). Each pool is first-touched by threads pinned to
// its node, so its pages are on that node.
//
// Output: one JSON object per line on stdout.
// Build: g++ -O3 -march=native -std=c++20 -pthread cpu_matvec.cpp -I<llama.cpp>/ggml/include
//        -L<llama.cpp>/build-cpu/bin -lggml -lggml-base -lggml-cpu -Wl,-rpath,<llama.cpp>/build-cpu/bin

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

static const int K_IN = 2048;                                // row length of gate and up (and down's rows out)
static const int F_EXP = 512;                                // expert FFN width (rows of gate and up)
static const int ROW_BYTES = K_IN / 256 * 144;               // one Q4_K row of 2048 values: 1152 bytes
static const size_t MAT_BYTES = (size_t) F_EXP * ROW_BYTES;  // 589,824 bytes
static const int SETS_PER_NODE = 96;
static const int STREAM_PASSES = 8;
static const int RESIDENT_PASSES = 200;
static const int REPS = 5;                                   // timed repetitions after one warm-up

struct Cpu {
    int node;
    int id;
};

// Logical CPUs of a node: one per physical core first (by core_id), then the hyper-thread siblings.
static std::vector<int> node_cpus(int node) {
    std::vector<int> all;
    for (int c = 0; c < 512; ++c) {
        char path[256];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpu%d", node, c);
        if (FILE * f = fopen(path, "r")) {
            fclose(f);
            all.push_back(c);
        }
    }
    std::vector<int> first, rest;
    std::set<int> seen;
    for (int c : all) {
        char path[256];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        int core = -1;
        std::ifstream(path) >> core;
        (seen.insert(core).second ? first : rest).push_back(c);
    }
    first.insert(first.end(), rest.begin(), rest.end());
    return first;
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Pool {
    int node = 0;
    size_t n_mats = 0;
    std::vector<uint8_t> data;
};

// Fills the pool with random Q4_K rows. The threads are pinned to the node first, so the pages are local.
static void fill_pool(Pool & p, int node, size_t n_mats) {
    p.node = node;
    p.n_mats = n_mats;
    p.data.resize(n_mats * MAT_BYTES);
    std::vector<int> cpus = node_cpus(node);
    const int nt = std::min<int>((int) cpus.size(), 12);
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&, t] {
            pin(cpus[t]);
            std::mt19937 rng(1234 + node * 100 + t);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> row(K_IN);
            for (size_t m = t; m < n_mats; m += nt) {
                for (int r = 0; r < F_EXP; ++r) {
                    for (auto & v : row) v = dist(rng);
                    ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(), p.data.data() + m * MAT_BYTES + (size_t) r * ROW_BYTES,
                                        0, 1, K_IN, nullptr);
                }
            }
        });
    }
    for (auto & th : ts) th.join();
}

enum Mode { MATVEC_STREAM, READ_STREAM, MATVEC_RESIDENT };

struct Thread {
    int cpu;
    int pool;   // index into pools
    int r0, r1; // rows owned by this thread
};

struct Measure {
    double gb_s_median, gb_s_min, gb_s_max, ms_per_pass;
    double gweights_s;
};

static Measure run(const std::vector<int> & node_list, int nthreads, Mode mode, std::vector<Pool> & pools,
                   const std::vector<uint8_t> & xq8, float * sink) {
    // thread placement: round-robin over the nodes, then the node's CPU list in order
    std::vector<std::vector<int>> cpu_of(node_list.size());
    for (size_t k = 0; k < node_list.size(); ++k) cpu_of[k] = node_cpus(node_list[k]);
    std::vector<int> per_node_count(node_list.size(), 0);
    for (int t = 0; t < nthreads; ++t) per_node_count[t % node_list.size()]++;
    std::vector<Thread> th(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        int k = t % (int) node_list.size();
        int rank = t / (int) node_list.size();
        int members = per_node_count[k];
        th[t].cpu = cpu_of[k][rank % cpu_of[k].size()];
        th[t].pool = k;
        th[t].r0 = (int) ((long) F_EXP * rank / members);
        th[t].r1 = (int) ((long) F_EXP * (rank + 1) / members);
    }
    const int passes = mode == MATVEC_RESIDENT ? RESIDENT_PASSES : STREAM_PASSES;
    // bytes read from DRAM (or L3) per timed repetition
    double bytes_per_rep = 0;
    for (size_t k = 0; k < node_list.size(); ++k) {
        size_t mats = mode == MATVEC_RESIDENT ? 1 : pools[node_list[k]].n_mats;
        bytes_per_rep += (double) passes * mats * MAT_BYTES;
    }
    std::vector<double> gbs, ms;
    for (int rep = 0; rep <= REPS; ++rep) {
        std::vector<double> t0(nthreads), t1(nthreads);
        std::barrier start(nthreads);
        std::vector<std::thread> ts;
        for (int t = 0; t < nthreads; ++t) {
            ts.emplace_back([&, t] {
                pin(th[t].cpu);
                const Pool & p = pools[node_list[th[t].pool]];
                const size_t mats = mode == MATVEC_RESIDENT ? 1 : p.n_mats;
                const uint8_t * base = p.data.data();
                float acc = 0.0f;
                start.arrive_and_wait();
                t0[t] = now_s();
                for (int pass = 0; pass < passes; ++pass) {
                    for (size_t m = 0; m < mats; ++m) {
                        const uint8_t * mat = base + m * MAT_BYTES;
                        if (mode == READ_STREAM) {
                            __m256 s = _mm256_setzero_ps();
                            const uint8_t * a = mat + (size_t) th[t].r0 * ROW_BYTES;
                            const uint8_t * b = mat + (size_t) th[t].r1 * ROW_BYTES;
                            for (; a < b; a += 32) {
                                s = _mm256_add_ps(s, _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *) a)));
                            }
                            acc += _mm256_cvtss_f32(s);
                        } else {
                            for (int r = th[t].r0; r < th[t].r1; ++r) {
                                float out = 0.0f;
                                ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot(
                                    K_IN, &out, 0, mat + (size_t) r * ROW_BYTES, 0, xq8.data(), 0, 1);
                                acc += out;
                            }
                        }
                    }
                }
                t1[t] = now_s();
                sink[t * 16] = acc;   // keeps the work from being optimized away
            });
        }
        for (auto & x : ts) x.join();
        if (rep == 0) continue;   // warm-up
        double sec = *std::max_element(t1.begin(), t1.end()) - *std::min_element(t0.begin(), t0.end());
        gbs.push_back(bytes_per_rep / sec / 1e9);
        ms.push_back(sec * 1e3 / passes);
    }
    double ms_med = median(ms);
    double elems_per_pass = bytes_per_rep / passes / ROW_BYTES * K_IN;
    Measure m;
    m.gb_s_median = median(gbs);
    m.gb_s_min = *std::min_element(gbs.begin(), gbs.end());
    m.gb_s_max = *std::max_element(gbs.begin(), gbs.end());
    m.ms_per_pass = ms_med;
    m.gweights_s = elems_per_pass / (ms_med * 1e-3) / 1e9;
    return m;
}

int main() {
    ggml_quantize_init(GGML_TYPE_Q4_K);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(K_IN);
    for (auto & v : x) v = dist(rng);
    const ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    std::vector<uint8_t> xq8(ggml_row_size(tr->vec_dot_type, K_IN));
    tr->from_float(x.data(), xq8.data(), K_IN);

    std::vector<Pool> pools(2);
    fill_pool(pools[0], 0, SETS_PER_NODE * 3);
    fill_pool(pools[1], 1, SETS_PER_NODE * 3);
    float sink[16 * 64] = {0};

    struct Cfg { const char * name; std::vector<int> nodes; int threads; Mode mode; };
    const std::vector<Cfg> cfgs = {
        {"matvec stream", {0}, 1, MATVEC_STREAM},     {"matvec stream", {0}, 12, MATVEC_STREAM},
        {"matvec stream", {0}, 24, MATVEC_STREAM},    {"matvec stream", {1}, 1, MATVEC_STREAM},
        {"matvec stream", {1}, 12, MATVEC_STREAM},    {"matvec stream", {1}, 24, MATVEC_STREAM},
        {"matvec stream", {0, 1}, 24, MATVEC_STREAM}, {"matvec stream", {0, 1}, 48, MATVEC_STREAM},
        {"read stream", {0}, 1, READ_STREAM},         {"read stream", {0}, 12, READ_STREAM},
        {"read stream", {0}, 24, READ_STREAM},        {"read stream", {1}, 1, READ_STREAM},
        {"read stream", {1}, 12, READ_STREAM},        {"read stream", {1}, 24, READ_STREAM},
        {"read stream", {0, 1}, 24, READ_STREAM},     {"read stream", {0, 1}, 48, READ_STREAM},
        {"matvec resident", {0}, 1, MATVEC_RESIDENT}, {"matvec resident", {0}, 12, MATVEC_RESIDENT},
        {"matvec resident", {0}, 24, MATVEC_RESIDENT},
    };
    for (const auto & c : cfgs) {
        Measure m = run(c.nodes, c.threads, c.mode, pools, xq8, sink);
        std::string nodes;
        for (int n : c.nodes) nodes += std::to_string(n);
        printf("{\"test\": \"%s\", \"numa_nodes\": \"%s\", \"threads\": %d, \"gb_s_median\": %.2f, "
               "\"gb_s_min\": %.2f, \"gb_s_max\": %.2f, \"ms_per_pass_median\": %.4f, "
               "\"gweights_per_s_median\": %.3f, \"q4k_matrix_bytes\": %zu}\n",
               c.name, nodes.c_str(), c.threads, m.gb_s_median, m.gb_s_min, m.gb_s_max, m.ms_per_pass,
               m.gweights_s, MAT_BYTES);
        fflush(stdout);
    }
    return 0;
}
