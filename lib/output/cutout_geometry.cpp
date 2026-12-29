// Which samples a cutout is made of, and what a ring must keep for it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <dmt/common/types.hpp>
#include <fmt/format.h>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>
#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

#include "lib/internal/cutout_internal.hpp"

namespace frost::output::cutout {

namespace {

double inverse_square(double f) { return 1.0 / (f * f); }

// The pyramid level whose blocks are at most half a time bin, so that at
// least two of them make a bin (all bins of 1 sample read level 0).
int level_of(uint32_t factor) {
    int level = 0;
    while (level + 1 < kLevels &&
           2 * level_factor(level + 1) <= static_cast<int64_t>(factor)) {
        ++level;
    }
    return level;
}

// `ntime` bins of `factor` samples, of which bin `centre` has its middle at
// sample `middle` (at 1/f^2 = inv_ref).
Gather make_gather(double middle,
                   double centre,
                   uint32_t factor,
                   SizeType ntime,
                   double slope,
                   double inv_ref) {
    Gather out;
    out.start    = middle - ((centre + 0.5) * static_cast<double>(factor));
    out.slope    = slope;
    out.inv_ref  = inv_ref;
    out.level    = level_of(factor);
    out.residual = static_cast<int32_t>(static_cast<int64_t>(factor) /
                                        level_factor(out.level));
    out.ntime    = static_cast<int32_t>(ntime);
    return out;
}

// Samples a gather reads over `band`, with up to `extra` samples of delay per
// 1/f^2 about `inv_pivot` either way.
SampleRange gather_samples(const Gather& g,
                           const Axis& axis,
                           const Band& band,
                           double extra,
                           double inv_pivot) {
    // The delay is monotonic in 1/f^2: the first and last channel bound it.
    const auto lowest  = axis.inv_f2[band.chan_lo];
    const auto highest = axis.inv_f2[band.chan_lo + band.nchan - 1];
    const auto at      = [&](double inv, double per_inv) {
        return first_block(g.start + (g.slope * (inv - g.inv_ref)) +
                               (per_inv * (inv - inv_pivot)),
                           g.level);
    };
    const auto [lo, hi] =
        std::minmax({at(lowest, -extra), at(lowest, extra), at(highest, -extra),
                     at(highest, extra)});
    const auto factor = level_factor(g.level);
    return {.first = lo * factor,
            .last =
                (hi + (static_cast<int64_t>(g.ntime) * g.residual)) * factor};
}

Band make_band(const Axis& axis,
               SizeType chan_lo,
               SizeType nchan,
               SizeType nfreq) {
    Band out;
    out.chan_lo    = chan_lo;
    out.nchan      = nchan;
    out.inv_lo     = inverse_square(axis.edge(chan_lo));
    out.inv_hi     = inverse_square(axis.edge(chan_lo + nchan));
    const auto inv = [&](SizeType c) { return axis.inv_f2[chan_lo + c]; };
    // Channels ascend and 1/f^2 falls, so sub-bands are contiguous. Those
    // narrower than a channel can be empty: they are left out.
    const auto sub_of = [&](SizeType c) {
        if (nchan <= kSubbands) {
            return c;
        }
        const double x =
            std::max(0.0, (out.inv_lo - inv(c)) / (out.inv_lo - out.inv_hi));
        return std::min(kSubbands - 1, static_cast<SizeType>(
                                           x * static_cast<double>(kSubbands)));
    };
    SizeType first = 0;
    while (first < nchan) {
        const auto sub = sub_of(first);
        SizeType last  = first;
        double sum     = 0.0;
        while (last < nchan && sub_of(last) == sub) {
            sum += inv(last++);
        }
        out.sub_first.push_back(static_cast<int32_t>(first));
        out.sub_inv.push_back(sum / static_cast<double>(last - first));
        first = last;
    }
    out.sub_first.push_back(static_cast<int32_t>(nchan));

    out.weighted = nchan < nfreq;
    for (SizeType r = 0; r < nfreq; ++r) {
        if (out.weighted) {
            out.row_first.push_back(static_cast<int32_t>(r * nchan / nfreq));
            out.row_last.push_back(
                static_cast<int32_t>((((r + 1) * nchan) + nfreq - 1) / nfreq));
        } else {
            const auto bound = [&](SizeType row) {
                return static_cast<int32_t>(((row * nchan) + nfreq - 1) /
                                            nfreq);
            };
            out.row_first.push_back(bound(r));
            out.row_last.push_back(bound(r + 1));
        }
    }
    return out;
}

} // namespace

Axis::Axis(SizeType nchans_in, double fch1, double foff, double tsamp_in)
    : nchans(nchans_in),
      df(std::abs(foff)),
      tsamp(tsamp_in),
      descending(foff < 0.0) {
    if (nchans == 0 || !is_positive_finite(df) || !is_positive_finite(tsamp) ||
        !is_finite(fch1)) {
        throw std::invalid_argument("cutouts: invalid observing setup");
    }
    const double lowest =
        descending ? fch1 + (static_cast<double>(nchans - 1) * foff) : fch1;
    f_bottom = lowest - (0.5 * df);
    if (!(f_bottom > 0.0)) {
        throw std::invalid_argument("cutouts: the band reaches 0 MHz");
    }
    inv_f2.reserve(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        inv_f2.push_back(
            inverse_square(f_bottom + ((static_cast<double>(c) + 0.5) * df)));
    }
}

void SampleRange::extend(const SampleRange& other) noexcept {
    if (other.empty()) {
        return;
    }
    if (empty()) {
        *this = other;
        return;
    }
    first = std::min(first, other.first);
    last  = std::max(last, other.last);
}

uint32_t time_factor(SizeType width) noexcept {
    uint32_t factor = 1;
    while (factor < kMaxTimeFactor &&
           4 * static_cast<SizeType>(factor) <= width) {
        factor *= 2;
    }
    return factor;
}

std::pair<SizeType, SizeType> best_channels(const search::Giant& candidate,
                                            const Axis& axis) {
    const bool best = candidate.has_best_extent();
    const auto a    = best ? candidate.best_chan_begin : candidate.chan_begin;
    const auto b    = best ? candidate.best_chan_end : candidate.chan_end;
    if (b < a || b >= axis.nchans) {
        throw std::invalid_argument(
            fmt::format("cutouts: candidate channels {} to {} are not in an "
                        "input of {} channels",
                        a, b, axis.nchans));
    }
    if (axis.descending) {
        return {axis.nchans - 1 - b, axis.nchans - a};
    }
    return {a, b + 1};
}

uint8_t band_depth(SizeType width, SizeType nchans) noexcept {
    if (width == 0 || width > nchans) {
        return kUnknownDepth;
    }
    // How far 2^depth such bands are from filling the whole one.
    const auto off = [&](unsigned depth) {
        const auto all = width << depth;
        return all > nchans ? all - nchans : nchans - all;
    };
    unsigned depth = 0;
    while (off(depth + 1) < off(depth)) {
        ++depth;
    }
    const auto slack = depth == 0 ? 0 : (SizeType{2} << depth) - 1;
    return off(depth) <= slack ? static_cast<uint8_t>(depth) : kUnknownDepth;
}

GeometryPlanner::GeometryPlanner(config::CutoutConfig cfg,
                                 Axis axis,
                                 bool full_plane,
                                 double search_dm_max)
    : m_cfg(std::move(cfg)),
      m_axis(std::move(axis)),
      m_full_plane(full_plane),
      m_search_dm_max(search_dm_max) {}

int32_t GeometryPlanner::band_index(SizeType chan_lo, SizeType nchan) {
    const auto [it, added] = m_index.try_emplace(
        {chan_lo, nchan}, static_cast<int32_t>(m_bands.size()));
    if (added) {
        m_bands.push_back(make_band(m_axis, chan_lo, nchan, m_cfg.nfreq));
    }
    return it->second;
}

Geometry GeometryPlanner::plan(const search::Giant& candidate) {
    const auto best     = candidate.strongest_location();
    const auto width    = std::max<SizeType>(best.filter_width, 1);
    const auto [lo, hi] = best_channels(candidate, m_axis);
    const auto nchans   = m_axis.nchans;
    // The longest sweep that the coarsest DM-time bin still pads.
    constexpr double kMaxSweep = 0.5 * static_cast<double>(kMaxPadding) *
                                 static_cast<double>(kMaxTimeFactor);
    const double sweep =
        dmt::kDispConst * best.dm / m_axis.tsamp *
        (inverse_square(m_axis.edge(0)) - inverse_square(m_axis.edge(nchans)));
    if (!is_finite(best.dm) || best.dm < 0.0 || !is_finite(sweep) ||
        sweep > kMaxSweep) {
        throw std::invalid_argument(
            fmt::format("cutouts: cannot cut out a candidate at DM {}: its "
                        "sweep across the band is negative or too long",
                        best.dm));
    }
    const bool whole = m_cfg.subband_mode == config::CutoutSubbandMode::kFull;

    Geometry out;
    out.dm   = best.dm;
    out.band = whole ? band_index(0, nchans) : band_index(lo, hi - lo);
    if (m_full_plane) {
        out.full_band = band_index(0, nchans);
    }
    const auto& axis = m_axis;
    // Both bands exist by now, so the reference stays valid.
    const Band& band   = m_bands[static_cast<std::size_t>(out.band)];
    const double k     = dmt::kDispConst / axis.tsamp;
    const double slope = k * best.dm;
    // samp_idx is the pulse's last sample where it leaves the candidate's
    // band, at the lower edge. Every channel is delayed from the upper edge of
    // the plane's band by its centre frequency, so both ends use edges.
    const double centre_low = static_cast<double>(best.samp_idx) -
                              (0.5 * static_cast<double>(width - 1));
    const double inv_low    = inverse_square(axis.edge(lo));
    const auto centre_at    = [&](double inv) {
        return centre_low - (slope * (inv_low - inv));
    };
    const double inv_top = inverse_square(axis.edge(nchans));
    out.top_sample       = centre_at(inv_top);
    out.band_sample      = centre_at(band.inv_hi);

    const SizeType centre_bin = m_cfg.ntime / 2;
    const auto half           = static_cast<double>(centre_bin);
    const auto factor         = time_factor(width);
    out.tfactor_ft            = factor;
    // Sample centres are half a sample after the edges a gather counts from.
    out.freq_time = make_gather(out.band_sample + 0.5, half, factor,
                                m_cfg.ntime, slope, band.inv_hi);

    // DM axis: kZoomSweep bins of dispersion across the band either side of
    // the candidate, or 0 to twice its DM.
    const double inv_span = band.inv_lo - band.inv_hi;
    const auto nrows      = static_cast<double>(m_cfg.ndm);
    auto& rows            = out.rows;
    rows.nrows            = static_cast<int32_t>(m_cfg.ndm);
    double half_range     = best.dm;
    if (m_cfg.dmt_span == config::DmtSpan::kZoomed) {
        half_range     = static_cast<double>(kZoomSweep) *
                         static_cast<double>(factor) / (k * inv_span);
        rows.inv_pivot = 0.5 * (band.inv_lo + band.inv_hi);
    } else {
        rows.inv_pivot = band.inv_hi;
    }
    // The candidate is on row ndm / 2.
    const auto centre_row = static_cast<double>(m_cfg.ndm / 2);
    rows.step             = half_range / centre_row;
    rows.first            = -centre_row * rows.step;
    const double last     = rows.first + ((nrows - 1.0) * rows.step);
    // Samples of delay per 1/f^2 that the first row adds, the most of all, and
    // what they come to at the band's lower edge.
    const double extra = k * std::abs(rows.first);
    const double reach = extra * (band.inv_lo - rows.inv_pivot);
    auto dmt_factor    = factor;
    out.dm_time_exact  = m_cfg.dmt_exact;
    if (!out.dm_time_exact) {
        while (2.0 * reach / static_cast<double>(dmt_factor) >
               static_cast<double>(kMaxPadding)) {
            dmt_factor *= 2;
        }
        rows.pad = static_cast<int32_t>(
            std::ceil(reach / static_cast<double>(dmt_factor)));
    }
    rows.bins_per_dm   = k / static_cast<double>(dmt_factor);
    out.tfactor_dmt    = dmt_factor;
    out.dm_time_shares = !out.dm_time_exact && dmt_factor == factor;
    out.dm_time        = make_gather(
        out.band_sample + 0.5, half + static_cast<double>(rows.pad), dmt_factor,
        m_cfg.ntime + (2 * static_cast<SizeType>(rows.pad)), slope,
        band.inv_hi);
    if (m_cfg.dmt_span == config::DmtSpan::kZoomed &&
        best.dm + rows.first < 0.0) {
        out.extrapolated |= kNegativeDm;
    }
    if (m_search_dm_max > 0.0 && best.dm + last > m_search_dm_max) {
        out.extrapolated |= kAboveSearchDm;
    }
    if (dmt_factor != factor) {
        out.extrapolated |= kCoarseDmTime;
    }

    const auto needs = [&](const Gather& g, const Band& of, double per_inv) {
        const auto range = gather_samples(g, axis, of, per_inv, rows.inv_pivot);
        out.need[static_cast<std::size_t>(g.level)].extend(range);
        out.samples.extend(range);
    };
    needs(out.dm_time, band, out.dm_time_exact ? extra : 0.0);
    if (!out.dm_time_shares) {
        needs(out.freq_time, band, 0.0);
    }
    if (m_full_plane) {
        out.full_is_ft = out.full_band == out.band;
        out.full = make_gather(out.top_sample + 0.5, half, factor, m_cfg.ntime,
                               slope, inv_top);
        if (!out.full_is_ft) {
            needs(out.full, m_bands[static_cast<std::size_t>(out.full_band)],
                  0.0);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Ring sizes

RingCapacity round_capacity(RingCapacity capacity, SizeType gulp) {
    capacity[0] = std::max(capacity[0], gulp + kSuperblock);
    for (int level = 0; level < kLevels; ++level) {
        auto& blocks = capacity[static_cast<std::size_t>(level)];
        const auto group =
            kSuperblock / static_cast<SizeType>(level_factor(level));
        blocks = (blocks + group - 1) / group * group;
    }
    return capacity;
}

SizeType ring_bytes(const RingCapacity& capacity,
                    SizeType nchans,
                    SizeType sample_bytes) {
    SizeType per_channel = capacity[0] * sample_bytes;
    for (std::size_t level = 1; level < capacity.size(); ++level) {
        per_channel += capacity[level] * 2 * sizeof(uint16_t);
    }
    return per_channel * nchans;
}

RingCapacity plan_ring(const config::CutoutConfig& cfg,
                       const Axis& axis,
                       const SearchReach& reach) {
    // Plan the candidates that need the most history: every width, over the
    // DM range in octaves (the DM-time plane's time bin depends on it), in
    // the full band and in sub-bands at every depth, staggered ones too.
    const bool subbands = reach.subband_levels > 0;
    GeometryPlanner planner(
        cfg, axis,
        subbands && cfg.subband_mode == config::CutoutSubbandMode::kBestFull,
        reach.dm_max);
    std::vector<std::pair<SizeType, SizeType>> bands{{0, axis.nchans}};
    for (SizeType depth = 1; depth <= reach.subband_levels; ++depth) {
        const SizeType halves = SizeType{2} << depth;
        for (SizeType i = 0; i + 2 <= halves; ++i) {
            const auto lo = i * axis.nchans / halves;
            const auto hi = (i + 2) * axis.nchans / halves;
            if (hi > lo) {
                bands.emplace_back(lo, hi);
            }
        }
    }
    std::vector<double> dms{reach.dm_min};
    double dm = reach.dm_max;
    while (dm > reach.dm_min && dm > 0.01) {
        dms.push_back(dm);
        dm *= 0.5;
    }
    // Far enough from sample 0 for no window to start before it.
    constexpr SizeType kAt = SizeType{1} << 40U;
    RingCapacity out{};
    for (SizeType width = 1; width <= reach.boxcar_max; width *= 2) {
        for (const auto& [lo, hi] : bands) {
            for (const double dm : dms) {
                search::Giant g;
                g.dm           = dm;
                g.samp_idx     = kAt;
                g.filter_width = std::min(2 * width - 1, reach.boxcar_max);
                g.chan_begin   = axis.descending ? axis.nchans - hi : lo;
                g.chan_end = axis.descending ? axis.nchans - 1 - lo : hi - 1;
                const auto geometry = planner.plan(g);
                // Reported up to report_lag late, and not before its data
                // are complete; seen up to a gulp after either.
                const auto seen =
                    std::max(static_cast<int64_t>(kAt + reach.report_lag),
                             geometry.samples.last) +
                    static_cast<int64_t>(reach.gulp);
                for (std::size_t level = 0; level < out.size(); ++level) {
                    const auto& need = geometry.need[level];
                    if (need.empty()) {
                        continue;
                    }
                    const auto factor = level_factor(static_cast<int>(level));
                    const auto blocks = static_cast<SizeType>(
                        ((seen - need.first) / factor) + 2);
                    out[level] = std::max(out[level], blocks);
                }
            }
        }
    }
    return round_capacity(out, reach.gulp);
}

// ---------------------------------------------------------------------------
// Ring clock

void RingClock::advance(int64_t start,
                        SizeType n,
                        std::span<const uint8_t> mask) {
    if (mask.size() != nchans) {
        throw std::invalid_argument(
            "cutouts: mask length does not match the channels");
    }
    if (start < end) {
        throw std::invalid_argument("cutouts: samples must not go back");
    }
    if (start != end) {
        begin = start;
    }
    end = start + static_cast<int64_t>(n);
    // Masks repeat from gulp to gulp: keep each once.
    auto same = std::ranges::find_if(masks, [&](const auto& known) {
        return std::ranges::equal(known, mask);
    });
    if (same == masks.end()) {
        masks.emplace_back(mask.begin(), mask.end());
        same = masks.end() - 1;
    }
    epochs.push_back(
        {.first = start, .mask = static_cast<uint32_t>(same - masks.begin())});
}

int64_t RingClock::oldest(int level) const noexcept {
    const auto blocks =
        static_cast<int64_t>(capacity[static_cast<std::size_t>(level)]);
    const auto factor = level_factor(level);
    // The block that `end` falls in counts, however little of it is there.
    const int64_t last_block = (end + factor - 1) / factor;
    return std::max(begin, (last_block - blocks) * factor);
}

SizeType RingClock::epoch_of(int64_t sample) const noexcept {
    const auto after =
        std::ranges::upper_bound(epochs, sample, {}, &MaskEpoch::first);
    return after == epochs.begin()
               ? 0
               : static_cast<SizeType>(after - epochs.begin()) - 1;
}

bool RingClock::holds(const Geometry& geometry) const noexcept {
    for (int level = 0; level < kLevels; ++level) {
        const auto& need = geometry.need[static_cast<std::size_t>(level)];
        if (need.empty()) {
            continue;
        }
        if (capacity[static_cast<std::size_t>(level)] == 0 ||
            std::max<int64_t>(need.first, 0) < oldest(level)) {
            return false;
        }
    }
    return true;
}

} // namespace frost::output::cutout
