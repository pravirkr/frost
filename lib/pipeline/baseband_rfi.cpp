#include "lib/internal/baseband_rfi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>

#include <dmt/algorithms/baseband_filterbank.hpp>
#include <fmt/format.h>

#include <frost/pipeline/baseband.hpp>

#ifdef FROST_ENABLE_GPU
#include "lib/internal/device.hpp"
#endif

namespace frost::pipeline::baseband {

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// The view: rows of about this many seconds, and at least this many rows
// per analysis block so the cleaner's statistics are stable.
constexpr double kViewTsamp     = 0.5E-3;
constexpr SizeType kMinViewRows = 256;
// Samples per subband the noise statistics are measured on.
constexpr SizeType kStatSamples    = 16384;
constexpr SizeType kMinStatSamples = 64;

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Standard normal deviates, drawn once (Box-Muller on a counter); noise
// samples pick from them by hash, four elements per 64-bit hash, so a fill
// costs no transcendental functions.
constexpr SizeType kNormalBits = 16;
const std::vector<float>& normal_table() {
    static const std::vector<float> kTable = [] {
        std::vector<float> out(SizeType{1} << kNormalBits);
        for (SizeType i = 0; i < out.size(); i += 2) {
            const auto h  = mix64(i);
            const auto u1 = (static_cast<double>(h >> 40U) + 0.5) / 16777216.0;
            const auto u2 =
                (static_cast<double>(h & 0xFFFFFFULL) + 0.5) / 16777216.0;
            const auto r     = std::sqrt(-2.0 * std::log(u1));
            const auto theta = 2.0 * std::numbers::pi * u2;
            out[i]           = static_cast<float>(r * std::cos(theta));
            out[i + 1]       = static_cast<float>(r * std::sin(theta));
        }
        return out;
    }();
    return kTable;
}

SizeType sample_bytes(const psrio::BasebandSource& source) {
    return static_cast<SizeType>(source.npol()) *
           static_cast<SizeType>(source.ndim()) *
           static_cast<SizeType>(source.nbit()) / 8;
}

dmt::BasebandFilterbankConfig view_config(const config::PipelineConfig& cfg,
                                          const psrio::BasebandSource& source,
                                          std::span<const std::uint64_t> groups,
                                          const RfiViewGeometry& geom) {
    dmt::BasebandFilterbankConfig c;
    c.f_center     = static_cast<float>(source.center_frequency());
    c.bw_sub       = static_cast<float>(std::abs(source.foff()));
    c.nsub         = static_cast<SizeType>(source.nchan());
    c.block_nsamps = geom.block;
    c.n_v          = geom.n_v;
    c.tscrunch     = geom.tscrunch;
    c.per_pol      = false;
    c.format       = baseband_format(source, cfg.baseband.sideband);
    if (groups.size() > 1) {
        c.subband_groups.assign(groups.begin(), groups.end());
    }
    return c;
}

// The cleaner's channel and time strategies only: cell-level excision,
// fills and transforms change the view, which nothing searches.
prepare::rfi::RfiConfig view_rfi_config(const config::PipelineConfig& cfg) {
    auto r = cfg.rfi;
    r.zap_chans.clear();
    r.narrow.enabled         = false;
    r.kadane_channel.enabled = false;
    r.zero_dm                = prepare::rfi::ZeroDMMode::kOff;
    r.equalize               = false;
    r.fill                   = prepare::rfi::FillMode::kMean;
    return r;
}

prepare::rfi::BlockLayout view_layout(const dmt::BasebandFilterbankConfig& c,
                                      const RfiViewGeometry& geom,
                                      double tbin) {
    const double df =
        static_cast<double>(c.bw_sub) / static_cast<double>(geom.n_v);
    const double f_min =
        static_cast<double>(c.f_center) -
        (0.5 * static_cast<double>(c.bw_sub) * static_cast<double>(c.nsub));
    return {.nchans     = c.nsub * geom.n_v,
            .max_nsamps = geom.rows,
            .dtype      = DataType::kFloat32,
            .tsamp      = static_cast<double>(geom.tscrunch * geom.hop) * tbin,
            .f0         = f_min + (0.5 * df),
            .df         = df};
}

// Sorted, disjoint union of `spans`.
void merge_spans(std::vector<psrio::SampleSpan>& spans) {
    std::ranges::sort(spans, {}, &psrio::SampleSpan::start);
    std::size_t out = 0;
    for (const auto& s : spans) {
        if (s.count == 0) {
            continue;
        }
        if (out > 0 && s.start <= spans[out - 1].start + spans[out - 1].count) {
            auto& last = spans[out - 1];
            const auto end =
                std::max(last.start + last.count, s.start + s.count);
            last.count = end - last.start;
            continue;
        }
        spans[out++] = s;
    }
    spans.resize(out);
}

} // namespace

VoltageCodec::VoltageCodec(const dmt::BasebandFormat& format)
    : m_nbits(static_cast<unsigned>(format.nbits)),
      m_signed(format.is_signed),
      m_msb_first(format.msb_first),
      m_levels(format.levels_2bit) {
    if (m_nbits != 2 && m_nbits != 4 && m_nbits != 8) {
        throw std::invalid_argument(
            "frost baseband: noise replacement needs 2, 4 or 8-bit samples");
    }
}

float VoltageCodec::decode(const std::byte* sample, SizeType e) const {
    const unsigned per_byte = 8U / m_nbits;
    const auto byte         = std::to_integer<unsigned>(sample[e / per_byte]);
    const auto i            = static_cast<unsigned>(e % per_byte);
    const auto shift    = m_msb_first ? 8U - (m_nbits * (i + 1U)) : m_nbits * i;
    const unsigned mask = (1U << m_nbits) - 1U;
    const auto code     = (byte >> shift) & mask;
    if (m_nbits == 2) {
        return m_levels[code];
    }
    const auto half = 1U << (m_nbits - 1U);
    if (m_signed) {
        return static_cast<float>(code >= half
                                      ? static_cast<int>(code) -
                                            static_cast<int>(1U << m_nbits)
                                      : static_cast<int>(code));
    }
    return static_cast<float>(static_cast<int>(code) - static_cast<int>(half));
}

void VoltageCodec::encode(std::byte* sample, SizeType e, float value) const {
    unsigned code = 0;
    if (m_nbits == 2) {
        float best = std::numeric_limits<float>::max();
        for (unsigned c = 0; c < 4; ++c) {
            const auto d = std::abs(value - m_levels[c]);
            if (d < best) {
                best = d;
                code = c;
            }
        }
    } else {
        const int half = static_cast<int>(1U << (m_nbits - 1U));
        const auto q   = static_cast<int>(
            std::clamp(std::lround(value), static_cast<long>(-half),
                       static_cast<long>(half - 1)));
        code = m_signed ? static_cast<unsigned>(q) & ((1U << m_nbits) - 1U)
                        : static_cast<unsigned>(q + half);
    }
    const unsigned per_byte = 8U / m_nbits;
    auto& byte              = sample[e / per_byte];
    const auto i            = static_cast<unsigned>(e % per_byte);
    const auto shift    = m_msb_first ? 8U - (m_nbits * (i + 1U)) : m_nbits * i;
    const unsigned mask = ((1U << m_nbits) - 1U) << shift;
    byte                = std::byte{static_cast<unsigned char>(
        (std::to_integer<unsigned>(byte) & ~mask) | (code << shift))};
}

class BasebandRfi::Impl {
public:
    Impl(const config::PipelineConfig& cfg,
         const psrio::BasebandSource& source,
         const dmt::plans::CohFDMTPlan& plan,
         const dmt::Exec& exec,
         std::span<const std::uint64_t> groups,
         SizeType search_stride)
        : m_geom(geometry(source, plan.get_n_p(), search_stride)),
          m_exec(exec),
          m_nsub(static_cast<SizeType>(source.nchan())),
          m_slot(sample_bytes(source)),
          m_descending(source.foff() < 0.0),
          m_codec(baseband_format(source, cfg.baseband.sideband)),
          m_seed(cfg.rfi.seed),
          m_fb(view_config(cfg, source, groups, m_geom), exec),
          m_cleaner(view_rfi_config(cfg),
                    view_layout(m_fb.get_config(), m_geom, source.tsamp()),
                    cfg.baseline_length) {
        if (m_fb.get_output_nsamps() != m_geom.rows ||
            m_fb.get_stride_nsamps() != m_geom.stride) {
            throw std::logic_error("frost baseband: RFI view geometry");
        }
        const auto mask = m_cleaner.channel_mask();
        m_static.assign(mask.begin(), mask.end());
        m_view.resize(m_fb.get_output_size());
        m_mean.assign(m_nsub * kSampleElements, 0.0F);
        m_rms.assign(m_nsub * kSampleElements, 0.0F);
        m_have_stats.assign(m_nsub, 0U);
        SizeType first = 0;
        std::vector<SizeType> bytes;
        for (const auto n : groups) {
            m_group_first.push_back(first);
            m_group_nchan.push_back(static_cast<SizeType>(n));
            bytes.push_back(static_cast<SizeType>(n) * m_geom.block * m_slot);
            first += static_cast<SizeType>(n);
        }
#ifdef FROST_ENABLE_GPU
        if (exec.backend != dmt::Backend::kCPU) {
            m_upload.emplace(exec.backend, exec.device, bytes);
            m_device_view.emplace(exec.backend, exec.device, m_view.size());
        }
#endif
        if (exec.backend == dmt::Backend::kCPU) {
            m_staging.resize(groups.size());
            m_staging_spans.resize(groups.size());
            for (std::size_t g = 0; g < groups.size(); ++g) {
                m_staging[g].resize(bytes[g]);
                m_staging_spans[g] = m_staging[g];
            }
        }
        m_n_p    = plan.get_n_p();
        m_nchans = plan.get_nchans();
        if (m_fb.get_n_v() != m_n_p || m_fb.get_nchans() != m_nchans) {
            throw std::logic_error("frost baseband: RFI view channel mismatch");
        }
    }

    RfiViewGeometry m_geom;
    dmt::Exec m_exec;
    SizeType m_nsub;
    SizeType m_slot;
    bool m_descending;
    VoltageCodec m_codec;
    std::uint64_t m_seed;
    dmt::algorithms::BasebandFilterbank m_fb;
    prepare::rfi::RFICleaner m_cleaner;
    std::vector<std::uint8_t> m_static;
    std::vector<float> m_view;
    std::vector<SizeType> m_group_first;
    std::vector<SizeType> m_group_nchan;
    std::vector<std::vector<std::uint8_t>> m_staging;
    std::vector<std::span<const std::uint8_t>> m_staging_spans;
#ifdef FROST_ENABLE_GPU
    std::optional<pipeline::device::BasebandUpload> m_upload;
    std::optional<pipeline::device::DeviceFloats> m_device_view;
#endif
    // Noise statistics per (recorded subband, element).
    std::vector<float> m_mean;
    std::vector<float> m_rms;
    std::vector<std::uint8_t> m_have_stats;
    std::vector<psrio::SampleSpan> m_spans;
    // View channels match CohFDMTPlan's edge-aligned grid 1-to-1 (n_v == n_p).
    SizeType m_n_p    = 0;
    SizeType m_nchans = 0;
    struct Flagged {
        SizeType start = 0;
        SizeType end   = 0;
        std::vector<std::uint8_t> channels; // view/plan channels, 1 = flagged
    };
    std::deque<Flagged> m_flagged;
    std::vector<std::uint8_t> m_plan_mask;
    RfiTotals m_totals;

    std::span<std::uint8_t> staging(SizeType g) {
#ifdef FROST_ENABLE_GPU
        if (m_upload)
            return m_upload->host(g);
#endif
        return m_staging.at(g);
    }

    // Recorded subband `m`'s first sample in the staging.
    const std::byte* staged(SizeType m) {
        std::size_t g = 0;
        while (m >= m_group_first[g] + m_group_nchan[g]) {
            ++g;
        }
        const auto c = m - m_group_first[g];
        return std::as_bytes(staging(g)).data() + (c * m_geom.block * m_slot);
    }

    // Mean and rms of every (subband, element) over a sample of the staged
    // block, leaving out `exclude` (stream spans, sorted). Subbands with
    // too few clean samples keep their last statistics.
    void measure(SizeType start,
                 SizeType valid,
                 std::span<const psrio::SampleSpan> exclude) {
        const auto step = std::max<SizeType>(1, valid / kStatSamples);
        const auto nsub = static_cast<std::int64_t>(m_nsub);
#pragma omp parallel for schedule(static)
        for (std::int64_t mi = 0; mi < nsub; ++mi) {
            const auto m    = static_cast<SizeType>(mi);
            const auto* src = staged(m);
            std::array<double, kSampleElements> sum{};
            std::array<double, kSampleElements> sum2{};
            SizeType n    = 0;
            std::size_t j = 0;
            for (SizeType i = 0; i < valid; i += step) {
                const auto t = start + i;
                while (j < exclude.size() &&
                       exclude[j].start + exclude[j].count <= t) {
                    ++j;
                }
                if (j < exclude.size() && exclude[j].start <= t) {
                    continue;
                }
                const auto* sample = src + (i * m_slot);
                for (SizeType e = 0; e < kSampleElements; ++e) {
                    const double x = m_codec.decode(sample, e);
                    sum[e] += x;
                    sum2[e] += x * x;
                }
                ++n;
            }
            if (n < kMinStatSamples && m_have_stats[m] != 0) {
                continue;
            }
            for (SizeType e = 0; e < kSampleElements; ++e) {
                const auto k    = (m * kSampleElements) + e;
                const auto nn   = static_cast<double>(std::max<SizeType>(n, 1));
                const auto mean = sum[e] / nn;
                m_mean[k]       = static_cast<float>(mean);
                m_rms[k]        = static_cast<float>(
                    std::sqrt(std::max(0.0, (sum2[e] / nn) - (mean * mean))));
            }
            if (n > 0) {
                m_have_stats[m] = 1U;
            }
        }
    }

    void fill(SizeType m, SizeType t, std::byte* dst, SizeType n) const {
        const auto* mean              = m_mean.data() + (m * kSampleElements);
        const auto* rms               = m_rms.data() + (m * kSampleElements);
        const auto seed               = mix64(m_seed);
        const auto& table             = normal_table();
        constexpr std::uint64_t kMask = (std::uint64_t{1} << kNormalBits) - 1;
        for (SizeType i = 0; i < n; ++i) {
            auto* sample = dst + (i * m_slot);
            auto h       = mix64((((t + i) * m_nsub) + m) ^ seed);
            for (SizeType e = 0; e < kSampleElements; ++e) {
                m_codec.encode(sample, e,
                               mean[e] + (rms[e] * table[h & kMask]));
                h >>= kNormalBits;
            }
        }
    }

    void fill_staging(SizeType start,
                      std::span<const psrio::SampleSpan> spans) {
        for (std::size_t g = 0; g < m_group_first.size(); ++g) {
            auto* base = std::as_writable_bytes(staging(g)).data();
            for (SizeType c = 0; c < m_group_nchan[g]; ++c) {
                auto* chan = base + (c * m_geom.block * m_slot);
                for (const auto& s : spans) {
                    fill(m_group_first[g] + c, s.start,
                         chan + ((s.start - start) * m_slot), s.count);
                }
            }
        }
    }

    void run_view(dmt::Stream stream) {
#ifdef FROST_ENABLE_GPU
        if (m_upload) {
            const auto groups = m_upload->upload(stream);
            m_fb.execute<std::uint8_t>(groups, m_device_view->device(), stream);
            m_device_view->download(m_view, stream);
            return;
        }
#endif
        (void)stream;
        m_fb.execute<std::uint8_t>(
            std::span<const std::span<const std::uint8_t>>(m_staging_spans),
            std::span<float>(m_view));
    }

    std::span<const psrio::SampleSpan>
    analyse(SizeType start,
            SizeType valid,
            std::span<const psrio::SampleSpan> gaps,
            dmt::Stream stream) {
        m_spans.assign(gaps.begin(), gaps.end());
        for (const auto& g : gaps) {
            m_totals.samples_gap += g.count;
        }
        m_totals.last       = {};
        const auto row_step = m_geom.tscrunch * m_geom.hop;
        const auto overlap  = m_geom.n_v - m_geom.hop;
        SizeType rows       = m_geom.rows;
        if (valid < m_geom.block) {
            rows = valid > overlap
                       ? std::min(rows, (valid - overlap) / row_step)
                       : 0;
        }
        if (rows > 0) {
            // The view sees noise where the recorder lost samples.
            if (!gaps.empty()) {
                measure(start, valid, gaps);
                fill_staging(start, gaps);
            }
            auto t = Clock::now();
            run_view(stream);
            m_totals.view_s += seconds_since(t);

            t                 = Clock::now();
            const auto nchans = m_fb.get_nchans();
            m_cleaner.execute({reinterpret_cast<std::uint8_t*>(m_view.data()),
                               rows * nchans * sizeof(float)});
            m_totals.last    = m_cleaner.report();
            const auto flags = m_cleaner.time_flags();
            for (SizeType r = 0; r < flags.size() && r < rows; ++r) {
                if (flags[r] == 0) {
                    continue;
                }
                ++m_totals.rows_flagged;
                const auto lo = r * row_step;
                const auto hi = std::min(lo + row_step + overlap, valid);
                m_spans.push_back({start + lo, hi - lo});
            }
            const auto mask = m_cleaner.channel_mask();
            Flagged entry;
            bool any = false;
            entry.channels.assign(nchans, 0U);
            for (SizeType v = 0; v < nchans; ++v) {
                if (mask[v] == 0 && m_static[v] != 0) {
                    entry.channels[v] = 1U;
                    any               = true;
                }
            }
            if (any) {
                entry.start = start;
                entry.end   = start + (rows * row_step) + overlap;
                m_flagged.push_back(std::move(entry));
                ++m_totals.blocks_chan_rfi;
            }
            m_totals.clean_s += seconds_since(t);
        }
        m_totals.rows += rows;
        ++m_totals.blocks;
        merge_spans(m_spans);
        const auto t = Clock::now();
        if (!m_spans.empty()) {
            measure(start, valid, m_spans);
        }
        m_totals.stats_s += seconds_since(t);
        for (const auto& s : m_spans) {
            m_totals.samples_noise += s.count;
        }
        return m_spans;
    }

    std::span<const std::uint8_t>
    plan_mask(SizeType p, std::span<const SizeType> offsets, SizeType block) {
        const auto min_off = std::ranges::min(offsets);
        while (!m_flagged.empty() && m_flagged.front().end <= p + min_off) {
            m_flagged.pop_front();
        }
        m_plan_mask.assign(m_nchans, 1U);
        bool any = false;
        // Each subband's own read window of the block; view channels match
        // plan channels 1-to-1.
        for (SizeType s = 0; s < m_nsub; ++s) {
            const auto m  = m_descending ? m_nsub - 1 - s : s;
            const auto lo = p + offsets[m];
            const auto hi = lo + block;
            for (const auto& f : m_flagged) {
                if (f.start >= hi || f.end <= lo) {
                    continue;
                }
                for (SizeType u = 0; u < m_n_p; ++u) {
                    const auto c = (s * m_n_p) + u;
                    if (f.channels[c] != 0) {
                        m_plan_mask[c] = 0U;
                        any            = true;
                    }
                }
            }
        }
        if (!any) {
            return {};
        }
        return m_plan_mask;
    }

    RfiMemory memory() const {
        RfiMemory out;
        const auto fb = m_fb.get_memory_usage().total();
        out.host = m_view.size() * sizeof(float) + m_cleaner.memory_usage();
        const SizeType staging = m_nsub * m_geom.block * m_slot;
        out.host += staging;
        if (m_exec.backend == dmt::Backend::kCPU) {
            out.host += fb;
        } else {
            out.device = fb + staging + (m_view.size() * sizeof(float));
        }
        return out;
    }
};

RfiViewGeometry BasebandRfi::geometry(const psrio::BasebandSource& source,
                                      SizeType n_p,
                                      SizeType search_stride) {
    if (n_p < 1 || n_p > 4096) {
        throw std::invalid_argument(fmt::format(
            "frost baseband: the RFI view has the search's {} channels per "
            "subband, but it needs a count in [1, 4096]; choose another "
            "--tsamp",
            n_p));
    }
    RfiViewGeometry g;
    g.n_v              = n_p;
    g.hop              = std::max<SizeType>(1, g.n_v / 2);
    const auto frame_s = static_cast<double>(g.hop) * source.tsamp();
    g.tscrunch         = std::max<SizeType>(
        1, static_cast<SizeType>(std::llround(kViewTsamp / frame_s)));
    const auto row_step = g.tscrunch * g.hop;
    g.rows              = std::max(kMinViewRows, search_stride / row_step);
    g.stride            = g.rows * row_step;
    g.block             = g.stride + (g.n_v - g.hop);
    return g;
}

RfiMemory BasebandRfi::estimate_memory(const config::PipelineConfig& cfg,
                                       const psrio::BasebandSource& source,
                                       const dmt::Exec& exec,
                                       std::span<const std::uint64_t> groups,
                                       SizeType n_p,
                                       SizeType search_stride) {
    const auto geom = geometry(source, n_p, search_stride);
    const auto fbc  = view_config(cfg, source, groups, geom);
    const auto fb =
        dmt::algorithms::BasebandFilterbank::estimate_memory(fbc, exec);
    const auto layout  = view_layout(fbc, geom, source.tsamp());
    const auto cleaner = prepare::rfi::RFICleaner::estimate_memory(
        view_rfi_config(cfg), layout, cfg.baseline_length,
        static_cast<SizeType>(std::max(exec.nthreads, 1)));
    const auto view    = layout.nchans * geom.rows * sizeof(float);
    const auto staging = fbc.nsub * geom.block * sample_bytes(source);
    RfiMemory out;
    out.host = view + cleaner + staging;
    if (exec.backend == dmt::Backend::kCPU) {
        out.host += fb.total();
    } else {
        out.device = fb.total() + staging + view;
    }
    return out;
}

BasebandRfi::BasebandRfi(const config::PipelineConfig& cfg,
                         const psrio::BasebandSource& source,
                         const dmt::plans::CohFDMTPlan& plan,
                         const dmt::Exec& exec,
                         std::span<const std::uint64_t> groups,
                         SizeType search_stride)
    : m_impl(std::make_unique<Impl>(
          cfg, source, plan, exec, groups, search_stride)) {}
BasebandRfi::BasebandRfi(BasebandRfi&&) noexcept            = default;
BasebandRfi& BasebandRfi::operator=(BasebandRfi&&) noexcept = default;
BasebandRfi::~BasebandRfi()                                 = default;

const RfiViewGeometry& BasebandRfi::view() const noexcept {
    return m_impl->m_geom;
}
RfiMemory BasebandRfi::memory() const noexcept { return m_impl->memory(); }
const RfiTotals& BasebandRfi::totals() const noexcept {
    return m_impl->m_totals;
}
std::span<std::uint8_t> BasebandRfi::staging(SizeType g) {
    return m_impl->staging(g);
}
std::span<const psrio::SampleSpan>
BasebandRfi::analyse(SizeType start,
                     SizeType valid,
                     std::span<const psrio::SampleSpan> gaps,
                     dmt::Stream stream) {
    return m_impl->analyse(start, valid, gaps, stream);
}
void BasebandRfi::fill(SizeType m,
                       SizeType t,
                       std::byte* dst,
                       SizeType n) const {
    m_impl->fill(m, t, dst, n);
}
std::span<const std::uint8_t> BasebandRfi::plan_mask(
    SizeType p, std::span<const SizeType> offsets, SizeType block) {
    return m_impl->plan_mask(p, offsets, block);
}

} // namespace frost::pipeline::baseband
