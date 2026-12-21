#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace residual_vocal {
using StereoHop = std::array<float, 256>;
using Vector = std::array<double, 256>;

inline double dot(const Vector& a, const Vector& b) {
  double value = 0.;
  for (size_t i = 0; i < a.size(); ++i) value += a[i] * b[i];
  return value;
}

inline double scale(double a, double b) { return a / (b > 0. ? b : 1.); }

inline StereoHop corrected(const StereoHop& mix, const StereoHop& anchor, const float* extra, int valid) {
  static const double factor = std::pow(10., .05 / 10.);
  Vector m{}, v{}, y{}, offset{}, dry{};
  for (int ch = 0; ch < 2; ++ch) {
    for (int k = 0; k < valid; ++k) {
      const int i = 128 * ch + k;
      m[i] = mix[i];
      v[i] = anchor[i];
      y[i] = anchor[i] + .7f * extra[i];
      offset[i] = y[i] - m[i];
      dry[i] = v[i] - m[i];
    }
  }
  const double zeroLimit = factor * dot(v, v), mixLimit = factor * dot(dry, dry);
  auto feasible = [&](const auto& wave) {
    double atZero = 0., atMix = 0.;
    for (size_t i = 0; i < m.size(); ++i) {
      const double x = wave[i], r = x - m[i];
      atZero += x*x;
      atMix += r*r;
    }
    return atZero <= zeroLimit && atMix <= mixLimit;
  };

  Vector nearest = y;
  if (!feasible(y)) {
    const double origin = std::sqrt(std::clamp(scale(zeroLimit, dot(y,y)), 0., 1.));
    for (size_t i = 0; i < m.size(); ++i) nearest[i] = origin * y[i];
    const double distance = std::sqrt(dot(m,m));
    double otherDistance = 0.;
    for (size_t i = 0; i < m.size(); ++i) {
      const double err = nearest[i] - m[i];
      otherDistance += err*err;
    }
    if (distance > 0. && otherDistance > mixLimit) {
      const double atMix = std::sqrt(std::clamp(scale(mixLimit, dot(offset,offset)), 0., 1.));
      for (size_t i = 0; i < m.size(); ++i) nearest[i] = m[i] + atMix * offset[i];
      // Projection onto the mixture ball has its own radius by construction.
      if (dot(nearest, nearest) > zeroLimit) {
        Vector axis{}, perpendicular{}, alternative{};
        for (size_t i = 0; i < m.size(); ++i) axis[i] = m[i] / distance;
        const double alongV = dot(v,axis), alongY = dot(y,axis);
        const double height = factor * alongV + (1.-factor) * distance * .5;
        const double radius = std::sqrt(zeroLimit);
        const double radial = std::sqrt(std::max(0., (radius-height)*(radius+height)));
        for (size_t i = 0; i < m.size(); ++i) {
          perpendicular[i] = y[i] - alongY*axis[i];
          alternative[i] = v[i] - alongV*axis[i];
        }
        const double length = std::sqrt(dot(perpendicular,perpendicular));
        const Vector& direction = length > 0. ? perpendicular : alternative;
        const double size = length > 0. ? length : std::sqrt(dot(alternative,alternative));
        for (size_t i = 0; i < m.size(); ++i) nearest[i] = height*axis[i] + radial*scale(direction[i],size);
      }
    }
  }
  StereoHop full{};
  for (size_t i = 0; i < m.size(); ++i) full[i] = static_cast<float>(nearest[i]);
  if (!feasible(full)) {
    const double radius = std::sqrt(zeroLimit), centerScale = scale(radius, radius+std::sqrt(mixLimit));
    for (size_t i = 0; i < m.size(); ++i)
      full[i] = std::nextafter(full[i], static_cast<float>(m[i]*centerScale));
    if (!feasible(full)) {
      for (size_t i = 0; i < m.size(); ++i)
        full[i] = static_cast<float>(nearest[i] + (m[i]*centerScale-nearest[i])*0x1p-18);
      if (!feasible(full)) {
        for (size_t i = 0; i < m.size(); ++i) full[i] = static_cast<float>(v[i]);
      }
    }
  }
  StereoHop result{};
  auto interpolate = [&](double strength) {
    for (size_t i = 0; i < m.size(); ++i)
      result[i] = static_cast<float>(v[i] + strength*(double(full[i])-v[i]));
  };
  interpolate(.75);
  if (!feasible(result)) {
    interpolate(.75*(1.-0x1p-18));
    if (!feasible(result)) {
      for (size_t i = 0; i < m.size(); ++i) result[i] = static_cast<float>(v[i]);
    }
  }
  return result;
}
}  // namespace residual_vocal
