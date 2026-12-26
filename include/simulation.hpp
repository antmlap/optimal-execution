#pragma once

#include "model.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <random>
#include <thread>

namespace execution {
using Schedules = std::array<Curve, 3>;
using Costs = std::array<Curve, 3>;
constexpr size_t block_size = 1024;

// One RNG stream per logical block, independent of worker count or scheduling.
// Each draw is shared across strategies. Prices move *after* each trade.
inline Costs simulate(const Model& m, const Schedules& x, size_t paths, unsigned threads,
                      uint64_t seed) {
    const std::array<double, 3> base = {moments(m, x[0]).mean, moments(m, x[1]).mean,
                                        moments(m, x[2]).mean};
    if (paths < 2 || !threads) throw std::invalid_argument("need >=2 paths and >=1 worker");
    const double vol = m.sigma * std::sqrt(m.dt());
    Costs result;
    for (auto& samples : result) samples.resize(paths);

    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const size_t begin = next.fetch_add(block_size);
            if (begin >= paths) break;
            std::mt19937_64 rng(seed + begin / block_size);
            std::normal_distribution<double> normal;
            for (size_t p = begin; p < std::min(paths, begin + block_size); ++p) {
                auto cost = base;
                for (int k = 1; k < m.steps; ++k) {
                    const double move = vol * normal(rng);
                    for (size_t s = 0; s < cost.size(); ++s)
                        cost[s] -= x[s][k] * move;
                }
                for (size_t s = 0; s < cost.size(); ++s) result[s][p] = cost[s];
            }
        }
    };
    {
        std::vector<std::jthread> pool;
        for (unsigned i = 0; i < threads; ++i) pool.emplace_back(worker);
    } // Join before moving the result.
    return result;
}

struct Estimate {
    double mean = 0, sd = 0, p95 = 0, es95 = 0, difference = 0, paired_se = 0;
};

inline Estimate estimate(const Curve& costs, const Curve& baseline) {
    const double n = static_cast<double>(costs.size());
    if (n < 2 || costs.size() != baseline.size()) throw std::invalid_argument("invalid sample sizes");
    Estimate v;
    double ss = 0, ds = 0;
    for (size_t i = 0; i < costs.size(); ++i) {
        const double diff = costs[i] - baseline[i];
        const double a = costs[i] - v.mean, b = diff - v.difference;
        v.mean += a / (i + 1);
        v.difference += b / (i + 1);
        ss += a * (costs[i] - v.mean);
        ds += b * (diff - v.difference);
    }
    v.sd = std::sqrt(ss / (n - 1));
    v.paired_se = std::sqrt(ds / ((n - 1) * n));
    auto sorted = costs;
    std::sort(sorted.begin(), sorted.end());
    v.p95 = sorted[static_cast<size_t>(std::ceil(0.95 * n)) - 1];
    const size_t tail = (costs.size() + 19) / 20;
    for (size_t i = 0; i < tail; ++i) v.es95 += sorted[sorted.size() - 1 - i] / tail;
    return v;
}
} // namespace execution
