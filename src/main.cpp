#include "simulation.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;
using namespace execution;

template <typename T> T number(std::string_view s) {
    T value{};
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (err != std::errc{} || end != s.data() + s.size()) throw std::invalid_argument("bad number: " + std::string(s));
    return value;
}

static std::ofstream csv(const fs::path& path, const char* header) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << std::setprecision(17) << header << '\n';
    return out;
}

int main(int argc, char** argv) try {
    Model m;
    unsigned threads = 4;
    size_t paths = 100000;
    uint64_t seed = 1729;
    fs::path folder = "run";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help") {
            std::cout << "execution [--steps 39] [--shares 1000000] [--spot 100] [--sigma 1.2]\n"
                "          [--eta 8e-8] [--gamma 2e-8] [--spread 0.005] [--lambda 3e-7]\n"
                "          [--paths 100000] [--threads 4] [--seed 1729] [--out run]\n";
            return 0;
        }
        if (++i == argc) throw std::invalid_argument("missing option value");
        const std::string_view value = argv[i];
        if (arg == "--steps") m.steps = number<int>(value);
        else if (arg == "--shares") m.shares = number<double>(value);
        else if (arg == "--spot") m.spot = number<double>(value);
        else if (arg == "--sigma") m.sigma = number<double>(value);
        else if (arg == "--eta") m.eta = number<double>(value);
        else if (arg == "--gamma") m.gamma = number<double>(value);
        else if (arg == "--spread") m.spread = number<double>(value);
        else if (arg == "--lambda") m.lambda = number<double>(value);
        else if (arg == "--threads") threads = number<unsigned>(value);
        else if (arg == "--paths") paths = number<size_t>(value);
        else if (arg == "--seed") seed = number<uint64_t>(value);
        else if (arg == "--out") folder = value;
        else throw std::invalid_argument("unknown option: " + std::string(arg));
    }
    m.validate();
    if (threads < 1 || threads > 256 || paths < 2 || paths > 10000000)
        throw std::invalid_argument("require 1..256 threads and 2..10000000 paths");
    const Schedules x{optimal(m), twap(m), vwap(m)};
    const auto dp = bellman(m);
    double error = 0;
    for (int i = 0; i <= m.steps; ++i) error = std::max(error, std::abs(x[0][i] - dp[i]));
    if (error > 1e-9 * m.shares) throw std::runtime_error("Bellman cross-check failed");
    const auto costs = simulate(m, x, paths, threads, seed);
    fs::create_directories(folder);

    auto inputs = csv(folder / "inputs.csv", "steps,shares,spot,sigma,eta,gamma,spread,lambda,paths,threads,seed");
    inputs << m.steps << ',' << m.shares << ',' << m.spot << ',' << m.sigma << ',' << m.eta << ','
           << m.gamma << ',' << m.spread << ',' << m.lambda << ',' << paths << ',' << threads << ',' << seed << '\n';
    inputs.close();
    auto inventory = csv(folder / "inventory.csv", "step,ac,twap,vwap,bellman");
    for (int i = 0; i <= m.steps; ++i)
        inventory << i << ',' << x[0][i] << ',' << x[1][i] << ',' << x[2][i] << ',' << dp[i] << '\n';
    inventory.close();

    auto report = csv(folder / "costs.csv",
        "strategy,expected_bp,sd_bp,objective_bp,mc_mean_bp,mc_sd_bp,p95_bp,es95_bp,delta_twap_bp,paired_se_bp");
    const char* names[] = {"AC", "TWAP", "VWAP"};
    const double bp = m.bp();
    std::cout << "Simulated " << paths << " shared paths. Max Bellman error (shares) " << error
              << "\nShortfall (bp)  Expected    StdDev  Mean+penalty    MC p95\n";
    for (size_t s = 0; s < x.size(); ++s) {
        const auto k = moments(m, x[s]);
        const auto v = estimate(costs[s], costs[1]);
        report << names[s] << ',' << k.mean / bp << ',' << std::sqrt(k.variance) / bp << ','
               << k.objective(m) / bp << ',' << v.mean / bp << ',' << v.sd / bp << ','
               << v.p95 / bp << ',' << v.es95 / bp << ',' << v.difference / bp << ',' << v.paired_se / bp << '\n';
        std::cout << std::fixed << std::setprecision(3) << std::setw(10) << names[s]
                  << std::setw(14) << k.mean / bp << std::setw(10) << std::sqrt(k.variance) / bp
                  << std::setw(14) << k.objective(m) / bp << std::setw(10) << v.p95 / bp << '\n';
    }
    report.close();

    auto frontier = csv(folder / "frontier.csv", "lambda,sd_bp,expected_bp");
    for (int i = -1; i <= 80; ++i) {
        Model f = m;
        f.lambda = (i < 0 || !m.sigma) ? 0 : (m.eta - 0.5 * m.gamma * m.dt()) /
                    (m.sigma * m.sigma) * std::pow(10.0, -3 + i / 10.0);
        f.validate();
        const auto k = moments(f, optimal(f));
        frontier << f.lambda << ',' << std::sqrt(k.variance) / bp << ',' << k.mean / bp << '\n';
    }
    frontier.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "execution: " << e.what() << '\n';
    return 1;
}
