#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace execution {
using Curve = std::vector<double>;

struct Model {
    int steps = 39;
    double shares = 1'000'000;
    double spot = 100;
    double sigma = 1.20;
    double eta = 8e-8;
    double gamma = 2e-8;
    double spread = 0.005;
    double lambda = 3e-7;

    // One trading day. Inventory is measured *after* each slice.
    double dt() const { return 1.0 / steps; }
    double cost_weight() const { return eta / dt() - gamma / 2; }
    double risk_weight() const { return lambda * sigma * sigma * dt(); }
    double bp() const { return shares * spot / 1e4; }

    void validate() const {
        for (double x : {shares, spot, sigma, eta, gamma, spread, lambda})
            if (!std::isfinite(x) || x < 0)
                throw std::invalid_argument("model parameters must be finite and nonnegative");
        if (steps < 1 || steps > 10000 || shares <= 0 || spot <= 0 || cost_weight() <= 0)
            throw std::invalid_argument("require 1..10000 steps, positive shares, price and eta/dt - gamma/2");
        if (!std::isfinite((cost_weight() + risk_weight() + gamma + sigma * sigma) *
                           shares * shares + spread * shares + bp()) || !(bp() > 0))
            throw std::invalid_argument("parameter range exceeds floating point precision");
    }
};

inline Curve twap(const Model& m) {
    Curve x(m.steps + 1);
    // Preserve the exact initial quantity even when shares * steps / steps rounds.
    x[0] = m.shares;
    for (int i = 1; i < m.steps; ++i)
        x[i] = m.shares * (m.steps - i) / m.steps;
    return x;
}

// U-shaped volume forecast, fixed before any price paths are drawn.
inline Curve vwap(const Model& m) {
    Curve x(m.steps + 1);
    for (int i = m.steps - 1; i >= 0; --i) {
        const double t = (i + 0.5) * m.dt() - 0.5;
        x[i] = x[i + 1] + 1.0 + 8.0 * t * t;
    }
    const double total = x[0];
    for (auto& v : x) v = m.shares * (v / total);
    return x;
}

inline Curve optimal(const Model& m) {
    if (m.risk_weight() == 0) return twap(m);
    const double z = 2 * std::asinh(0.5 * std::sqrt(m.risk_weight()) / std::sqrt(m.cost_weight()));
    if (z == 0) return twap(m);
    Curve x(m.steps + 1);
    x[0] = m.shares;
    // Evaluate the ratio of hyperbolic sines without overflow at high urgency.
    for (int i = 1; i < m.steps; ++i) {
        const double ratio = std::expm1(-2 * z * (m.steps - i)) / std::expm1(-2 * z * m.steps);
        x[i] = m.shares * std::exp(-i * z) * ratio;
    }
    return x;
}

// Backward induction on quadratic value functions. The last slice must liquidate.
inline Curve bellman(const Model& m) {
    Curve keep(m.steps);
    const double a = m.cost_weight();
    double future = a;
    for (int i = m.steps - 2; i >= 0; --i) {
        const double b = m.risk_weight() + future;
        keep[i] = a / (a + b);
        future = a * (b / (a + b));
    }
    Curve x(m.steps + 1);
    x[0] = m.shares;
    for (int i = 0; i < m.steps; ++i) x[i + 1] = keep[i] * x[i];
    return x;
}

struct Moments {
    double mean = 0;
    double variance = 0;
    double objective(const Model& m) const { return mean + m.lambda * variance; }
};

inline Moments moments(const Model& m, const Curve& x) {
    if (static_cast<int>(x.size()) != m.steps + 1 || x.front() != m.shares || x.back() != 0)
        throw std::invalid_argument("inventory must run from initial shares to zero");
    Moments k;
    for (int i = 1; i <= m.steps; ++i) {
        const double n = x[i - 1] - x[i];
        if (!std::isfinite(n) || n < 0) throw std::invalid_argument("invalid sell schedule");
        const double sold = m.shares - x[i - 1];
        k.mean += n * (m.gamma * sold + m.spread + m.eta * n / m.dt());
        k.variance += m.sigma * m.sigma * m.dt() * x[i] * x[i];
    }
    return k;
}
} // namespace execution
