#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>

#include <dmt/common/types.hpp>
#include <fmt/format.h>

#include <frost/common/numeric.hpp>
#include <frost/output/cand_writer.hpp>

#include "lib/internal/cutout_internal.hpp"

namespace frost::output {

namespace {
constexpr std::string_view kExtendedHeader =
    "#snr\tsamp_idx\ttime\tfilter_idx\tdm_idx\tdm\tmembers\tbegin\tend\t"
    "f_low\tf_high\tchan_begin\tchan_end\tsnr_best\tchan_begin_best\t"
    "chan_end_best\tn_extents\tsamp_idx_best\ttime_best\tdm_best\t"
    "width_best\tf_low_best\tf_high_best\tmjd_top\twidth_s\tbw_best_mhz\t"
    "subband_level\n";

void ensure_parent_dir(const std::filesystem::path& path) {
    const auto parent = path.parent_path();
    if (parent.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) {
        throw std::runtime_error(
            fmt::format("Cannot create output directory {}: {}",
                        parent.string(), ec.message()));
    }
}
} // namespace

CandWriter::CandWriter(const std::filesystem::path& path,
                       double dt,
                       OpenMode mode,
                       double t0,
                       CandFormatMeta meta)
    : m_dt(dt),
      m_t0(t0),
      m_meta(meta) {
    ensure_parent_dir(path);
    m_file.open(path, mode == OpenMode::kAppend
                          ? std::ios::out | std::ios::app
                          : std::ios::out | std::ios::trunc);
    if (!m_file) {
        throw std::runtime_error(
            fmt::format("Failed to open candidate file: {}", path.string()));
    }
    if (m_meta.format == config::CandFormat::kExtended &&
        mode == OpenMode::kTruncate) {
        m_file << kExtendedHeader;
        if (!m_file) {
            throw std::runtime_error(
                "Failed writing candidate header (disk full?)");
        }
    }
}

void CandWriter::write(std::span<const search::Giant> candidates,
                       SizeType first_samp_idx) {
    const bool extended = m_meta.format == config::CandFormat::kExtended;
    for (const auto& g : candidates) {
        const auto samp_idx = first_samp_idx + g.samp_idx;
        const auto begin    = first_samp_idx + g.begin;
        const auto end      = first_samp_idx + g.end;
        // double, printed with 10 digits: six significant digits (a float or
        // the stream default) resolve only 0.1 s at 10^4 s.
        const double time = m_t0 + (static_cast<double>(samp_idx) * m_dt);
        const auto best_begin =
            g.has_best_extent() ? g.best_chan_begin : g.chan_begin;
        const auto best_end =
            g.has_best_extent() ? g.best_chan_end : g.chan_end;
        const auto best        = g.strongest_location();
        const auto best_sample = first_samp_idx + best.samp_idx;
        const double best_time =
            m_t0 + (static_cast<double>(best_sample) * m_dt);

        m_file << g.snr << '\t' << samp_idx << '\t'
               << fmt::format("{:.10g}", time) << '\t' << g.filter_idx << '\t'
               << g.dm_idx << '\t' << fmt::format("{:.6f}", g.dm) << '\t'
               << g.members << '\t' << begin << '\t' << end << '\t' << g.f_low
               << '\t' << g.f_high << '\t' << g.chan_begin << '\t' << g.chan_end
               << '\t' << g.best_snr() << '\t' << best_begin << '\t' << best_end
               << '\t' << g.n_extents << '\t' << best_sample << '\t'
               << fmt::format("{:.10g}", best_time) << '\t'
               << fmt::format("{:.6f}", best.dm) << '\t' << best.filter_width
               << '\t' << best.f_low << '\t' << best.f_high;
        if (extended) {
            const auto width = std::max<SizeType>(best.filter_width, 1);
            const double width_s =
                static_cast<double>(best.filter_width) * m_dt;
            const double bw_best =
                std::max(0.0, static_cast<double>(best.f_high) -
                                  static_cast<double>(best.f_low));
            const uint8_t depth =
                (m_meta.nchans > 0 && best_end >= best_begin)
                    ? cutout::band_depth((best_end - best_begin) + 1,
                                         m_meta.nchans)
                    : cutout::kUnknownDepth;
            std::string mjd_col = "0";
            if (m_meta.start_mjd > 0.0) {
                const double half_width_s =
                    0.5 * static_cast<double>(width - 1) * m_dt;
                double delay_s = 0.0;
                if (m_meta.f_top_mhz > 0.0 && best.f_low > 0.0F) {
                    const double f_lo    = static_cast<double>(best.f_low);
                    const double inv_low = 1.0 / (f_lo * f_lo);
                    const double inv_top =
                        1.0 / (m_meta.f_top_mhz * m_meta.f_top_mhz);
                    delay_s = dmt::kDispConst * best.dm * (inv_low - inv_top);
                }
                const double top_s = (best_time - half_width_s) - delay_s;
                mjd_col = fmt::format("{:.12f}",
                                      m_meta.start_mjd + (top_s / 86400.0));
            }
            m_file << '\t' << mjd_col << '\t' << fmt::format("{:.6g}", width_s)
                   << '\t' << fmt::format("{:.6g}", bw_best) << '\t'
                   << static_cast<uint32_t>(depth);
        }
        m_file << '\n';
    }
    m_file.flush();
    if (!m_file) {
        throw std::runtime_error("Failed writing candidate file (disk full?)");
    }
}

std::string cand_filename(std::time_t utc, SizeType beam) {
    std::tm tm{};
    if (gmtime_r(&utc, &tm) == nullptr) {
        throw std::invalid_argument("Candidate filename UTC is out of range");
    }
    std::array<char, 32> buf{};
    const auto len =
        std::strftime(buf.data(), buf.size(), "%Y-%m-%d-%H:%M:%S", &tm);
    if (len == 0) {
        throw std::runtime_error("Cannot format candidate filename UTC");
    }
    return fmt::format("{}_{:02d}.cand", std::string_view(buf.data(), len),
                       beam);
}

namespace {

constexpr SizeType kStandardColumns = 23;
constexpr SizeType kExtendedColumns = 27;

// One row of a `.cand` file (standard 23-column or extended 27-column).
class CandRow {
public:
    CandRow(std::string_view line, std::string where)
        : m_where(std::move(where)) {
        const std::string_view original = line;
        std::size_t standard_end        = original.size();
        std::size_t pos                 = 0;
        while (true) {
            const auto tab = line.find('\t');
            if (m_count < kStandardColumns) {
                m_fields[m_count] = line.substr(0, tab);
            }
            ++m_count;
            if (tab == std::string_view::npos) {
                break;
            }
            pos += tab;
            if (m_count == kStandardColumns) {
                standard_end = pos;
            }
            ++pos;
            line.remove_prefix(tab + 1);
        }
        if (m_count != kStandardColumns && m_count != kExtendedColumns) {
            throw std::invalid_argument(
                fmt::format("{}: {} columns, expected {} or {}", m_where,
                            m_count, kStandardColumns, kExtendedColumns));
        }
        m_standard = original.substr(0, standard_end);
    }

    template <typename T> [[nodiscard]] T get(SizeType column) const {
        const auto text = m_fields[column];
        T value         = 0;
        const auto* end = text.data() + text.size();
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): `end` bounds it
        const auto [at, ec] = std::from_chars(text.data(), end, value);
        // NOLINTNEXTLINE(misc-const-correctness): reassigned for floats
        bool good = ec == std::errc{} && at == end && !text.empty();
        if constexpr (std::is_floating_point_v<T>) {
            good = good && is_finite(value);
        }
        if (!good) {
            throw std::invalid_argument(
                fmt::format("{}: column {} is not a number: '{}'", m_where,
                            column + 1, text));
        }
        return value;
    }

    [[nodiscard]] std::string_view standard_line() const noexcept {
        return m_standard;
    }

    [[noreturn]] void refuse(std::string_view why) const {
        throw std::invalid_argument(fmt::format("{}: {}", m_where, why));
    }

private:
    std::string m_where;
    std::array<std::string_view, kStandardColumns> m_fields{};
    std::string_view m_standard;
    SizeType m_count = 0;
};

CandRecord parse_cand_row(const CandRow& row) {
    CandRecord rec;
    auto& g           = rec.giant;
    g.snr             = row.get<float>(0);
    g.samp_idx        = row.get<SizeType>(1);
    rec.time_s        = row.get<double>(2);
    g.filter_idx      = row.get<SizeType>(3);
    g.dm_idx          = row.get<SizeType>(4);
    g.dm              = row.get<double>(5);
    g.members         = row.get<SizeType>(6);
    g.begin           = row.get<SizeType>(7);
    g.end             = row.get<SizeType>(8);
    g.f_low           = row.get<float>(9);
    g.f_high          = row.get<float>(10);
    g.chan_begin      = row.get<SizeType>(11);
    g.chan_end        = row.get<SizeType>(12);
    g.snr_best        = row.get<float>(13);
    g.best_chan_begin = row.get<SizeType>(14);
    g.best_chan_end   = row.get<SizeType>(15);
    g.n_extents       = row.get<SizeType>(16);
    rec.time_best_s   = row.get<double>(18);
    g.location_best   = search::CandidateLocation{
        .samp_idx     = row.get<SizeType>(17),
        .dm           = row.get<double>(19),
        .filter_width = row.get<SizeType>(20),
        .f_low        = row.get<float>(21),
        .f_high       = row.get<float>(22),
    };
    const auto& best = *g.location_best;
    if (g.chan_end < g.chan_begin || g.best_chan_end < g.best_chan_begin) {
        row.refuse("a channel range ends before it starts");
    }
    if (best.filter_width == 0 || best.filter_width > (SizeType{1} << 30U)) {
        row.refuse("width_best is out of range");
    }
    if (best.dm < 0.0) {
        row.refuse("dm_best is negative");
    }
    rec.standard_line = std::string(row.standard_line());
    return rec;
}

} // namespace

std::vector<CandRecord> read_cand_records(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::invalid_argument(
            fmt::format("Cannot open candidate file {}", path.string()));
    }
    std::vector<CandRecord> out;
    std::string line;
    for (SizeType number = 1; std::getline(in, line); ++number) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line.front() == '#') {
            continue;
        }
        out.push_back(parse_cand_row(
            CandRow(line, fmt::format("{}:{}", path.string(), number))));
    }
    return out;
}

double infer_cand_tsamp(std::span<const CandRecord> records) noexcept {
    if (records.empty()) {
        return 0.0;
    }
    SizeType min_i = 0;
    SizeType max_i = 0;
    for (SizeType i = 1; i < records.size(); ++i) {
        if (records[i].giant.samp_idx < records[min_i].giant.samp_idx) {
            min_i = i;
        }
        if (records[i].giant.samp_idx > records[max_i].giant.samp_idx) {
            max_i = i;
        }
    }
    const SizeType dsamp =
        records[max_i].giant.samp_idx - records[min_i].giant.samp_idx;
    if (dsamp > 0) {
        const double dt = records[max_i].time_s - records[min_i].time_s;
        if (is_finite(dt) && dt > 0.0) {
            return dt / static_cast<double>(dsamp);
        }
    }
    for (const auto& rec : records) {
        if (rec.giant.samp_idx > 0 && is_finite(rec.time_s) &&
            rec.time_s > 0.0) {
            return rec.time_s / static_cast<double>(rec.giant.samp_idx);
        }
    }
    for (const auto& rec : records) {
        const auto best_s = rec.giant.strongest_location().samp_idx;
        if (best_s > 0 && is_finite(rec.time_best_s) && rec.time_best_s > 0.0) {
            return rec.time_best_s / static_cast<double>(best_s);
        }
    }
    return 0.0;
}

} // namespace frost::output
