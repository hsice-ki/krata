// L3 prefetch microbenchmark for the expert-prediction study (issue #69, step 3). Single socket only: NUMA node 0,
// 12 worker threads on its physical cores, all expert memory on node 0 (run under numactl --cpunodebind=0 --membind=0).
//
// One expert is the Qwen3.6 FFN of one routed expert: gate (512 x 2048, Q4_K), up (512 x 2048, Q4_K) and down
// (2048 x 512, Q5_K), 1,900,544 bytes in total, the same mix as the real GGUF (about 1.9 MB).
//
// Per trial (a fresh expert set each time, L3 flushed first by reading a 192 MB buffer):
//   1. prefetch h experts (the first h of the set) into L3 with 12 threads, run to completion (untimed for the
//      matvec, timed separately as t_pf);
//   2. matvec of all 8 experts (gate, up, SiLU, quantize, down) with 12 threads; the h prefetched ones hit L3, the
//      other 8 - h come from DRAM. t_mv(h) is the time of this matvec.
// Window test: prefetch all 8 experts in order with a 0.3 ms deadline from the start of the prefetch phase. The bytes
// that complete and the number of whole experts that complete are the "fit in the window" figures.
//
// Output: one JSON object per line on stdout (summary per h, then the window test). Times are medians over REPS trials.
// Build: g++ -O3 -march=native -std=c++20 -pthread l3_prefetch.cpp -I<llama.cpp>/ggml/include -L<llama.cpp>/build-cpu/bin
//        -lggml -lggml-base -lggml-cpu -Wl,-rpath,<llama.cpp>/build-cpu/bin

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

static const int K_IN = 2048;     // gate and up input width
static const int F_EXP = 512;     // expert FFN width (gate and up rows, down input width)
static const int N_USED = 8;      // experts per token per layer
static const int NT = 12;         // worker threads, one per physical core of node 0
static const int N_SETS = 16;     // expert sets in the pool (8 experts each)
static const int REPS = 200;      // trials per h
static const int WINDOW_REPS = 200;
static const double WINDOW_S = 0.3e-3;
static const size_t FLUSH_BYTES = 192u << 20;

static const size_t ROW_Q4 = (size_t) K_IN / 256 * 144;          // Q4_K row of 2048 values: 1152 bytes
static const size_t ROW_Q5_DN = (size_t) F_EXP / 256 * 176;      // Q5_K row of 512 values: 352 bytes
static const size_t GU_BYTES = (size_t) F_EXP * ROW_Q4;          // 589,824
static const size_t DN_BYTES = (size_t) K_IN * ROW_Q5_DN;        // 720,896
static const size_t EXP_BYTES = 2 * GU_BYTES + DN_BYTES;         // 1,900,544

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[(size_t) (p * (v.size() - 1))];
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Logical CPUs of node 0, one per physical core first (same order as cpu_matvec.cpp).
static std::vector<int> node0_cpus() {
    std::vector<int> all;
    for (int c = 0; c < 512; ++c) {
        char path[256];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node0/cpu%d", c);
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

// Persistent workers: each job runs on all NT threads; the main thread waits for all of them.
struct Workers {
    std::vector<std::thread> th;
    std::vector<int> cpu;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::function<void(int)> job;
    bool quit = false;

    void start() {
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([this, t] {
                pin(cpu[t]);
                uint64_t seen = 0;
                while (true) {
                    uint64_t g;
                    while ((g = gen.load(std::memory_order_acquire)) == seen) {
                        _mm_pause();
                    }
                    seen = g;
                    job(t);
                    done.fetch_add(1, std::memory_order_release);
                    if (quit) return;
                }
            });
        }
    }
    void run(std::function<void(int)> f) {
        job = std::move(f);
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_acq_rel);
        while (done.load(std::memory_order_acquire) < NT) {
            _mm_pause();
        }
    }
    void stop() {
        quit = true;
        run([](int) {});
        for (auto & t : th) t.join();
    }
};

struct Pool {
    std::vector<uint8_t> data;   // N_SETS * N_USED experts, each EXP_BYTES, 64-byte aligned
    uint8_t * expert(int set, int e) { return data.data() + ((size_t) set * N_USED + e) * EXP_BYTES; }
};

// Fills the pool with quantized random weights; the workers are pinned to node 0, so the pages are first-touched there.
static void fill_pool(Pool & p, Workers & w) {
    const size_t n = (size_t) N_SETS * N_USED * EXP_BYTES;
    p.data.resize(n + 64);
    w.run([&](int t) {
        std::mt19937 rng(1234 + t);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> row(K_IN);
        const int total = N_SETS * N_USED;
        for (int e = t; e < total; e += NT) {
            uint8_t * base = p.data.data() + (size_t) e * EXP_BYTES;
            for (int r = 0; r < F_EXP; ++r) {
                for (auto & v : row) v = dist(rng);
                ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(), base + (size_t) r * ROW_Q4, 0, 1, K_IN, nullptr);
                ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(), base + GU_BYTES + (size_t) r * ROW_Q4, 0, 1, K_IN,
                                    nullptr);
            }
            for (int r = 0; r < K_IN; ++r) {
                for (int i = 0; i < F_EXP; ++i) row[i] = dist(rng);
                ggml_quantize_chunk(GGML_TYPE_Q5_K, row.data(), base + 2 * GU_BYTES + (size_t) r * ROW_Q5_DN, 0, 1,
                                    F_EXP, nullptr);
            }
        }
    });
}

// Reads one slice of memory (one cache line per 64 bytes) and returns a checksum. The deadline is checked every
// 64 KB chunk; the bytes actually read are returned through *done_bytes.
static float touch(const uint8_t * p, size_t n, double deadline, size_t * done_bytes) {
    __m256i acc = _mm256_setzero_si256();
    size_t off = 0;
    const size_t chunk = 64 * 1024;
    while (off < n) {
        if (deadline > 0 && now_s() > deadline) {
            break;
        }
        const size_t end = std::min(n, off + chunk);
        for (size_t i = off; i < end; i += 64) {
            acc = _mm256_add_epi32(acc, _mm256_load_si256((const __m256i *) (p + i)));
        }
        off = end;
    }
    *done_bytes = off;
    alignas(32) int32_t tmp[8];
    _mm256_store_si256((__m256i *) tmp, acc);
    return (float) (tmp[0] ^ tmp[3]);
}

// Prefetch job: worker t reads its 1/NT slice of each of the first `count` experts of `set`, in order, until the
// deadline. prog[t] = bytes done in the slice sequence; fin[t] = number of experts fully read by worker t.
struct Prefetch {
    Pool * pool;
    int set;
    int count;
    double deadline;   // 0 = no deadline
    size_t prog[NT];
    int fin[NT];
    float sink[NT];
};

static void prefetch_job(Prefetch & pf, int t) {
    size_t total = 0;
    int fin = 0;
    for (int e = 0; e < pf.count; ++e) {
        const uint8_t * base = pf.pool->expert(pf.set, e);
        const size_t lo = (size_t) EXP_BYTES * t / NT / 64 * 64;
        const size_t hi = (size_t) EXP_BYTES * (t + 1) / NT / 64 * 64;
        size_t done = 0;
        pf.sink[t] += touch(base + lo, hi - lo, pf.deadline, &done);
        total += done;
        if (done < hi - lo) {
            break;
        }
        fin = e + 1;
    }
    pf.prog[t] = total;
    pf.fin[t] = fin;
}

// Per-worker row chunks.
struct Rows {
    int r0[NT], r1[NT];
    Rows(int n) {
        for (int t = 0; t < NT; ++t) {
            r0[t] = (int) ((long) n * t / NT);
            r1[t] = (int) ((long) n * (t + 1) / NT);
        }
    }
};

struct Matvec {
    Pool * pool;
    const ggml_type_traits_cpu * tr_q4;
    const ggml_type_traits_cpu * tr_q5;
    uint8_t * x8;                       // Q8_K of the input (K_IN)
    std::vector<uint8_t> a8[N_USED];    // Q8_K of each expert's activation (F_EXP)
    float g[N_USED][F_EXP], u[N_USED][F_EXP], d[N_USED][K_IN];
    float sink[NT];
};

static void gateup_job(Matvec & mv, int set, int t, const Rows & rows) {
    float acc = 0.0f;
    for (int e = 0; e < N_USED; ++e) {
        const uint8_t * base = mv.pool->expert(set, e);
        for (int r = rows.r0[t]; r < rows.r1[t]; ++r) {
            float out = 0.0f;
            mv.tr_q4->vec_dot(K_IN, &out, 0, base + (size_t) r * ROW_Q4, 0, mv.x8, 0, 1);
            mv.g[e][r] = out;
            out = 0.0f;
            mv.tr_q4->vec_dot(K_IN, &out, 0, base + GU_BYTES + (size_t) r * ROW_Q4, 0, mv.x8, 0, 1);
            mv.u[e][r] = out;
            acc += out;
        }
    }
    mv.sink[t] += acc;
}

static void down_job(Matvec & mv, int set, int t, const Rows & rows) {
    float acc = 0.0f;
    for (int e = 0; e < N_USED; ++e) {
        const uint8_t * base = mv.pool->expert(set, e) + 2 * GU_BYTES;
        for (int r = rows.r0[t]; r < rows.r1[t]; ++r) {
            float out = 0.0f;
            mv.tr_q5->vec_dot(F_EXP, &out, 0, base + (size_t) r * ROW_Q5_DN, 0, mv.a8[e].data(), 0, 1);
            mv.d[e][r] = out;
            acc += out;
        }
    }
    mv.sink[t] += acc;
}

// Between the two jobs: SiLU(gate) * up and the Q8_K quantization of each activation (single thread, ~us).
static void activation(Matvec & mv) {
    std::vector<float> act(F_EXP);
    for (int e = 0; e < N_USED; ++e) {
        for (int i = 0; i < F_EXP; ++i) {
            const float x = mv.g[e][i];
            act[i] = (x / (1.0f + std::exp(-x))) * mv.u[e][i];
        }
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(act.data(), mv.a8[e].data(), F_EXP);
    }
}

// The fixed input vector, quantized as llama.cpp does (Q8_K).
static void make_input(Matvec & mv) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(K_IN);
    for (auto & v : x) v = dist(rng);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), mv.x8, K_IN);
}

// Full FFN of 8 experts from `set`. Returns the matvec time in seconds (the activation step included).
static double matvec8(Workers & w, Matvec & mv, int set, const Rows & rows_gu, const Rows & rows_dn) {
    const double t0 = now_s();
    w.run([&](int t) { gateup_job(mv, set, t, rows_gu); });
    activation(mv);
    w.run([&](int t) { down_job(mv, set, t, rows_dn); });
    return now_s() - t0;
}

static void flush_l3(Workers & w, std::vector<uint8_t> & junk) {
    w.run([&](int t) {
        size_t done = 0;
        const size_t lo = junk.size() * t / NT, hi = junk.size() * (t + 1) / NT;
        volatile float s = touch(junk.data() + lo, hi - lo, 0, &done);
        (void) s;
    });
}

int main() {
    ggml_cpu_init();   // without it the CPU vec_dot returns 0 (checked: dot matches dequantized reference)
    ggml_quantize_init(GGML_TYPE_Q4_K);
    ggml_quantize_init(GGML_TYPE_Q5_K);
    const std::vector<int> cpus = node0_cpus();
    if ((int) cpus.size() < NT) {
        fprintf(stderr, "node 0 has %zu cpus, need %d\n", cpus.size(), NT);
        return 1;
    }
    Workers w;
    w.cpu.assign(cpus.begin(), cpus.begin() + NT);
    w.start();

    Pool pool;
    fill_pool(pool, w);

    std::vector<uint8_t> junk(FLUSH_BYTES);
    w.run([&](int t) {
        const size_t lo = junk.size() * t / NT, hi = junk.size() * (t + 1) / NT;
        std::memset(junk.data() + lo, 1, hi - lo);
    });

    static Matvec mv;   // static: zero-initialised sink
    mv.pool = &pool;
    mv.tr_q4 = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    mv.tr_q5 = ggml_get_type_traits_cpu(GGML_TYPE_Q5_K);
    static uint8_t x8[4096];
    mv.x8 = x8;
    make_input(mv);
    for (int e = 0; e < N_USED; ++e) {
        mv.a8[e].resize(ggml_row_size(mv.tr_q5->vec_dot_type, F_EXP));
    }
    const Rows rows_gu(F_EXP), rows_dn(K_IN);

    printf("{\"test\": \"config\", \"threads\": %d, \"numa_node\": 0, \"expert_bytes\": %zu, \"n_sets\": %d, "
           "\"flush_mb\": %zu, \"reps\": %d, \"window_ms\": %.3f}\n",
           NT, EXP_BYTES, N_SETS, FLUSH_BYTES >> 20, REPS, WINDOW_S * 1e3);
    fflush(stdout);

    // Matvec time vs h: h experts prefetched (complete), 8 - h from DRAM.
    double checksum_ref = 0.0;
    for (int h = 0; h <= N_USED; ++h) {
        std::vector<double> t_mv, t_pf;
        double cks = 0.0;
        for (int rep = 0; rep < REPS; ++rep) {
            const int set = rep % N_SETS;
            flush_l3(w, junk);
            Prefetch pf{};
            pf.pool = &pool;
            pf.set = set;
            pf.count = h;
            pf.deadline = 0;
            const double a = now_s();
            if (h > 0) {
                w.run([&](int t) { prefetch_job(pf, t); });
            }
            t_pf.push_back(now_s() - a);
            t_mv.push_back(matvec8(w, mv, set, rows_gu, rows_dn));
            if (rep == 0) {   // output checksum, outside the timed region: must be equal for every h
                double s = 0;
                for (int e = 0; e < N_USED; ++e)
                    for (int r = 0; r < K_IN; ++r) s += mv.d[e][r] * (1.0 + 1e-3 * r);
                cks = s;
            }
        }
        if (h == 0) checksum_ref = cks;
        printf("{\"test\": \"matvec_vs_h\", \"h\": %d, \"matvec_ms_median\": %.4f, \"matvec_ms_p10\": %.4f, "
               "\"matvec_ms_p90\": %.4f, \"prefetch_full_ms_median\": %.4f, \"prefetch_bytes_mb\": %.3f, "
               "\"dram_experts\": %d, \"checksum_rep0\": %.6g}\n",
               h, median(t_mv) * 1e3, pct(t_mv, 0.1) * 1e3, pct(t_mv, 0.9) * 1e3, median(t_pf) * 1e3,
               h * EXP_BYTES / 1e6, N_USED - h, cks);
        fflush(stdout);
    }

    // Window test: prefetch all 8 experts in order with a 0.3 ms deadline, from the start of the phase.
    std::vector<double> win_bytes, win_exp, win_ms;
    int hit_h[N_USED + 1] = {0};   // reps in which at least h whole experts finished
    for (int rep = 0; rep < WINDOW_REPS; ++rep) {
        const int set = rep % N_SETS;
        flush_l3(w, junk);
        Prefetch pf{};
        pf.pool = &pool;
        pf.set = set;
        pf.count = N_USED;
        const double a = now_s();
        pf.deadline = a + WINDOW_S;
        w.run([&](int t) { prefetch_job(pf, t); });
        const double el = now_s() - a;
        size_t bytes = 0;
        int fin = N_USED;
        for (int t = 0; t < NT; ++t) {
            bytes += pf.prog[t];
            fin = std::min(fin, pf.fin[t]);
        }
        win_bytes.push_back(bytes / 1e6);
        win_exp.push_back(fin);
        win_ms.push_back(el * 1e3);
        for (int h = 0; h <= fin; ++h) hit_h[h]++;
    }
    printf("{\"test\": \"window_0.3ms\", \"mb_read_median\": %.3f, \"mb_read_p10\": %.3f, \"mb_read_p90\": %.3f, "
           "\"whole_experts_median\": %.1f, \"whole_experts_min\": %.0f, \"elapsed_ms_median\": %.4f, "
           "\"reps_with_h_whole\": [%d, %d, %d, %d, %d, %d, %d, %d, %d]}\n",
           median(win_bytes), pct(win_bytes, 0.1), pct(win_bytes, 0.9), median(win_exp),
           *std::min_element(win_exp.begin(), win_exp.end()), median(win_ms), hit_h[0], hit_h[1], hit_h[2],
           hit_h[3], hit_h[4], hit_h[5], hit_h[6], hit_h[7], hit_h[8]);
    printf("{\"test\": \"checksum_h0\", \"value\": %.6g}\n", checksum_ref);
    fflush(stdout);

    w.stop();
    return 0;
}
