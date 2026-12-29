#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <dmt/common/backend.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <toml++/toml.h>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>

namespace frost::config {

namespace {

// toml++ is header-only and inherits fast-math. Check its numeric tokens'
// source text before converting values: parsing nan/inf by value can already
// lose their representation under finite-only compiler assumptions.
void validate_toml_literals(const toml::node& node, std::string_view text) {
    if (const auto* table = node.as_table()) {
        for (const auto& [key, value] : *table) {
            validate_toml_literals(value, text);
        }
    } else if (const auto* array = node.as_array()) {
        for (const auto& value : *array) {
            validate_toml_literals(value, text);
        }
    } else if (node.is_floating_point()) {
        const auto position = node.source().begin;
        std::size_t offset  = 0;
        for (std::size_t line = 1; line < position.line; ++line) {
            offset = text.find('\n', offset) + 1;
        }
        // TOML source columns count Unicode code points, not UTF-8 bytes.
        for (std::size_t column = 1; column < position.column; ++column) {
            ++offset;
            while (offset < text.size() &&
                   (static_cast<unsigned char>(text[offset]) & 0xC0U) ==
                       0x80U) {
                ++offset;
            }
        }
        auto token = text.substr(offset);
        if (token.starts_with('+') || token.starts_with('-')) {
            token.remove_prefix(1);
        }
        if (token.starts_with("nan") || token.starts_with("inf")) {
            throw std::invalid_argument(
                fmt::format("Non-finite TOML value at line {}, column {}",
                            position.line, position.column));
        }
    }
}

// The configuration names of an enum's values.
template <typename E, std::size_t N>
using Names = std::array<std::pair<E, std::string_view>, N>;

constexpr Names<prepare::rfi::FillMode, 3> kFillModes{{
    {prepare::rfi::FillMode::kNeighbour, "neighbour"},
    {prepare::rfi::FillMode::kMean, "mean"},
    {prepare::rfi::FillMode::kNoise, "noise"},
}};
constexpr Names<prepare::rfi::ZeroDMMode, 4> kZeroDMModes{{
    {prepare::rfi::ZeroDMMode::kOff, "off"},
    {prepare::rfi::ZeroDMMode::kSubtract, "subtract"},
    {prepare::rfi::ZeroDMMode::kZdot, "zdot"},
    {prepare::rfi::ZeroDMMode::kPoly, "poly"},
}};
constexpr Names<Sideband, 2> kSidebands{{
    {Sideband::kUpper, "upper"},
    {Sideband::kLower, "lower"},
}};
constexpr Names<dmt::PeakFindingMode, 3> kPeakModes{{
    {dmt::PeakFindingMode::kContiguousPeakPerWidth, "per_width"},
    {dmt::PeakFindingMode::kContiguousPeakAcrossWidths, "across_widths"},
    {dmt::PeakFindingMode::kAllAboveThreshold, "all"},
}};
constexpr Names<search::ClusterMode, 3> kClusterModes{{
    {search::ClusterMode::kOff, "off"},
    {search::ClusterMode::kChain, "chain"},
    {search::ClusterMode::kSeeded, "seeded"},
}};

constexpr Names<CandFormat, 2> kCandFormats{{
    {CandFormat::kStandard, "standard"},
    {CandFormat::kExtended, "extended"},
}};

constexpr Names<CutoutLayout, 2> kCutoutLayouts{{
    {CutoutLayout::kConsolidated, "consolidated"},
    {CutoutLayout::kPerCandidate, "per-candidate"},
}};
constexpr Names<CutoutDtype, 2> kCutoutDtypes{{
    {CutoutDtype::kFloat32, "fp32"},
    {CutoutDtype::kFloat16, "fp16"},
}};
constexpr Names<DmtSpan, 2> kDmtSpans{{
    {DmtSpan::kZoomed, "zoomed"},
    {DmtSpan::kFetch, "fetch"},
}};
constexpr Names<CutoutSubbandMode, 3> kCutoutSubbandModes{{
    {CutoutSubbandMode::kBestFull, "best-full"},
    {CutoutSubbandMode::kBest, "best"},
    {CutoutSubbandMode::kFull, "full"},
}};

template <typename E, std::size_t N>
E parse_enum(const Names<E, N>& names,
             std::string_view what,
             std::string_view s) {
    for (const auto& [value, name] : names) {
        if (name == s) {
            return value;
        }
    }
    throw std::invalid_argument(
        fmt::format("Unknown {}: '{}' ({})", what, s,
                    fmt::join(names | std::views::values, "|")));
}

template <typename E, std::size_t N>
std::string format_enum(const Names<E, N>& names, std::string_view what, E e) {
    for (const auto& [value, name] : names) {
        if (value == e) {
            return std::string(name);
        }
    }
    throw std::invalid_argument(fmt::format("Invalid {}", what));
}

} // namespace

prepare::rfi::FillMode fill_mode_from_string(std::string_view s) {
    return parse_enum(kFillModes, "RFI fill mode", s);
}
prepare::rfi::ZeroDMMode zero_dm_from_string(std::string_view s) {
    return parse_enum(kZeroDMModes, "zero-DM mode", s);
}
Sideband sideband_from_string(std::string_view s) {
    return parse_enum(kSidebands, "sideband", s);
}
dmt::PeakFindingMode peak_mode_from_string(std::string_view s) {
    return parse_enum(kPeakModes, "peak_mode", s);
}
search::ClusterMode cluster_mode_from_string(std::string_view s) {
    return parse_enum(kClusterModes, "cluster_mode", s);
}
std::string to_string(prepare::rfi::FillMode mode) {
    return format_enum(kFillModes, "RFI fill mode", mode);
}
std::string to_string(prepare::rfi::ZeroDMMode mode) {
    return format_enum(kZeroDMModes, "zero-DM mode", mode);
}
std::string to_string(Sideband sideband) {
    return format_enum(kSidebands, "sideband", sideband);
}
std::string to_string(dmt::PeakFindingMode mode) {
    return format_enum(kPeakModes, "peak_mode", mode);
}
std::string to_string(search::ClusterMode mode) {
    return format_enum(kClusterModes, "cluster_mode", mode);
}

CandFormat cand_format_from_string(std::string_view s) {
    return parse_enum(kCandFormats, "cand_format", s);
}
std::string to_string(CandFormat format) {
    return format_enum(kCandFormats, "cand_format", format);
}

CutoutLayout cutout_layout_from_string(std::string_view s) {
    return parse_enum(kCutoutLayouts, "cutout layout", s);
}
CutoutDtype cutout_dtype_from_string(std::string_view s) {
    return parse_enum(kCutoutDtypes, "cutout dtype", s);
}
DmtSpan dmt_span_from_string(std::string_view s) {
    return parse_enum(kDmtSpans, "cutout DM-time span", s);
}
CutoutSubbandMode cutout_subband_mode_from_string(std::string_view s) {
    return parse_enum(kCutoutSubbandModes, "cutout sub-band mode", s);
}
std::string to_string(CutoutLayout layout) {
    return format_enum(kCutoutLayouts, "cutout layout", layout);
}
std::string to_string(CutoutDtype dtype) {
    return format_enum(kCutoutDtypes, "cutout dtype", dtype);
}
std::string to_string(DmtSpan span) {
    return format_enum(kDmtSpans, "cutout DM-time span", span);
}
std::string to_string(CutoutSubbandMode mode) {
    return format_enum(kCutoutSubbandModes, "cutout sub-band mode", mode);
}

std::uint32_t parse_dada_key(std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument("PSRDADA key is empty");
    }
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    if (text.empty()) {
        throw std::invalid_argument("PSRDADA key is empty");
    }
    std::uint32_t value = 0;
    const auto* end     = text.data() + text.size();
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): `end` bounds it
    const auto [ptr, ec] = std::from_chars(text.data(), end, value, 16);
    if (ec != std::errc{} || ptr != end) {
        throw std::invalid_argument(
            "PSRDADA key must be a hex id such as dada or 0xdada");
    }
    return value;
}

namespace {

// Reads one TOML table: each field() takes a key's value if it is present.
// Wrong types, negative sizes (which would wrap to a huge SizeType) and keys
// no field asked for (typos such as `subbnad_levels`) are errors.
class TomlReader {
public:
    TomlReader(const toml::table& table, std::string path)
        : m_table(table),
          m_path(std::move(path)) {}

    template <typename T> void field(std::string_view key, T& value) {
        m_known.push_back(key);
        if (const auto* node = m_table.get(key)) {
            read(*node, qualified(key), value);
        }
    }
    // Any 64-bit pattern, held in TOML's signed integer.
    void bits(std::string_view key, uint64_t& value) {
        auto pattern = std::bit_cast<int64_t>(value);
        field(key, pattern);
        value = std::bit_cast<uint64_t>(pattern);
    }
    template <typename Visit> void table(std::string_view key, Visit&& visit) {
        m_known.push_back(key);
        const auto* node = m_table.get(key);
        if (node == nullptr) {
            return;
        }
        const auto* child = node->as_table();
        if (child == nullptr) {
            fail(qualified(key), "must be a table");
        }
        TomlReader reader(*child, qualified(key));
        std::forward<Visit>(visit)(reader);
        reader.reject_unknown();
    }
    void reject_unknown() const {
        for (const auto& [key, node] : m_table) {
            if (std::ranges::find(m_known, key.str()) == m_known.end()) {
                throw std::invalid_argument(fmt::format(
                    "Unknown config key '{}'", qualified(key.str())));
            }
        }
    }

private:
    [[noreturn]] static void fail(const std::string& key,
                                  std::string_view problem) {
        throw std::invalid_argument(
            fmt::format("Config key '{}' {}", key, problem));
    }
    static const toml::array& array(const toml::node& node,
                                    const std::string& key) {
        const auto* arr = node.as_array();
        if (arr == nullptr) {
            fail(key, "must be an array");
        }
        return *arr;
    }

    // Exact types: toml++'s value<T>() also turns bools into numbers and
    // whole floats into integers. A whole number is a valid float.
    template <typename T>
    static void read(const toml::node& node, const std::string& key, T& out) {
        if constexpr (std::is_same_v<T, bool>) {
            if (const auto value = node.value_exact<bool>()) {
                out = *value;
                return;
            }
        } else if constexpr (std::is_integral_v<T>) {
            if (const auto value = node.value_exact<int64_t>();
                value && std::in_range<T>(*value)) {
                out = static_cast<T>(*value);
                return;
            }
            if constexpr (std::is_unsigned_v<T>) {
                fail(key, "must be an integer >= 0");
            }
        } else if constexpr (std::is_floating_point_v<T>) {
            if (const auto value = node.value<double>();
                value && node.is_number()) {
                if (!is_finite(*value)) {
                    fail(key, "must be finite");
                }
                out = static_cast<T>(*value);
                return;
            }
        } else if constexpr (std::is_enum_v<T>) {
            std::string name;
            read(node, key, name);
            parse(name, out);
            return;
        } else if (const auto value = node.value<std::string>()) {
            out = *value;
            return;
        }
        fail(key, "has the wrong type");
    }
    // A number, or "auto" (nullopt).
    static void read(const toml::node& node,
                     const std::string& key,
                     std::optional<float>& out) {
        if (node.is_string()) {
            if (node.value<std::string>() != "auto") {
                fail(key, "must be a number or \"auto\"");
            }
            out.reset();
            return;
        }
        read(node, key, out.emplace());
    }
    static void read(const toml::node& node,
                     const std::string& key,
                     std::vector<std::string>& out) {
        out.clear();
        for (const auto& item : array(node, key)) {
            read(item, key, out.emplace_back());
            if (out.back().empty()) {
                fail(key, "entries must be non-empty strings");
            }
        }
    }
    static void read(const toml::node& node,
                     const std::string& key,
                     prepare::rfi::ChannelRange& out) {
        read_pair(node, key, out.start, out.end);
    }
    static void read(const toml::node& node,
                     const std::string& key,
                     prepare::rfi::FrequencyRange& out) {
        read_pair(node, key, out.lo, out.hi);
    }
    static void read(const toml::node& node,
                     const std::string& key,
                     std::optional<prepare::rfi::FrequencyRange>& out) {
        read(node, key, out.emplace());
    }
    template <typename Range>
    static void read(const toml::node& node,
                     const std::string& key,
                     std::vector<Range>& out) {
        out.clear();
        for (const auto& item : array(node, key)) {
            read(item, key, out.emplace_back());
        }
    }
    template <typename T>
    static void read_pair(const toml::node& node,
                          const std::string& key,
                          T& first,
                          T& last) {
        const auto& pair = array(node, key);
        if (pair.size() != 2) {
            fail(key, "takes pairs [first, last]");
        }
        read(pair[0], key, first);
        read(pair[1], key, last);
        if (last < first) {
            fail(key, "takes pairs with first <= last");
        }
    }

    static void parse(const std::string& s, prepare::rfi::FillMode& out) {
        out = fill_mode_from_string(s);
    }
    static void parse(const std::string& s, prepare::rfi::ZeroDMMode& out) {
        out = zero_dm_from_string(s);
    }
    static void parse(const std::string& s, Sideband& out) {
        out = sideband_from_string(s);
    }
    static void parse(const std::string& s, dmt::PeakFindingMode& out) {
        out = peak_mode_from_string(s);
    }
    static void parse(const std::string& s, search::ClusterMode& out) {
        out = cluster_mode_from_string(s);
    }
    static void parse(const std::string& s, CandFormat& out) {
        out = cand_format_from_string(s);
    }
    static void parse(const std::string& s, CutoutLayout& out) {
        out = cutout_layout_from_string(s);
    }
    static void parse(const std::string& s, CutoutDtype& out) {
        out = cutout_dtype_from_string(s);
    }
    static void parse(const std::string& s, DmtSpan& out) {
        out = dmt_span_from_string(s);
    }
    static void parse(const std::string& s, CutoutSubbandMode& out) {
        out = cutout_subband_mode_from_string(s);
    }
    static void parse(const std::string& s, dmt::Backend& out) {
        out = dmt::parse_backend(s);
    }

    std::string qualified(std::string_view key) const {
        return m_path.empty() ? std::string(key)
                              : fmt::format("{}.{}", m_path, key);
    }

    const toml::table& m_table;
    std::string m_path;
    std::vector<std::string_view> m_known;
};

// Writes one TOML table. Unset optional settings are left out: an absent key
// reads back as unset.
class TomlWriter {
public:
    explicit TomlWriter(toml::table& table) : m_table(table) {}

    template <typename T> void field(std::string_view key, const T& value) {
        if constexpr (std::is_same_v<T, SizeType>) {
            m_table.insert(key, integer(value));
        } else if constexpr (std::is_enum_v<T>) {
            m_table.insert(key, std::string(to_string(value)));
        } else {
            m_table.insert(key, value);
        }
    }
    void field(std::string_view key, const Sideband& value) {
        if (value != Sideband::kUnset) {
            m_table.insert(key, to_string(value));
        }
    }
    void field(std::string_view key, const std::optional<float>& value) {
        if (value) {
            m_table.insert(key, *value);
        } else {
            m_table.insert(key, "auto");
        }
    }
    void field(std::string_view key,
               const std::optional<prepare::rfi::FrequencyRange>& value) {
        if (value) {
            m_table.insert(key, item(*value));
        }
    }
    template <typename T>
    void field(std::string_view key, const std::vector<T>& values) {
        toml::array items;
        for (const auto& value : values) {
            items.push_back(item(value));
        }
        m_table.insert(key, std::move(items));
    }
    void bits(std::string_view key, uint64_t value) {
        m_table.insert(key, std::bit_cast<int64_t>(value));
    }
    template <typename Visit> void table(std::string_view key, Visit&& visit) {
        toml::table child;
        TomlWriter writer(child);
        std::forward<Visit>(visit)(writer);
        m_table.insert(key, std::move(child));
    }

private:
    static int64_t integer(SizeType n) {
        if (!std::in_range<int64_t>(n)) {
            throw std::invalid_argument(
                "Config size exceeds TOML signed integer range");
        }
        return static_cast<int64_t>(n);
    }
    static std::string_view item(std::string_view s) { return s; }
    static toml::array item(const prepare::rfi::ChannelRange& r) {
        return toml::array{integer(r.start), integer(r.end)};
    }
    static toml::array item(const prepare::rfi::FrequencyRange& r) {
        return toml::array{r.lo, r.hi};
    }

    toml::table& m_table;
};

// Every configuration key, once: read into a PipelineConfig by TomlReader,
// written from a const one by TomlWriter.
template <typename Codec, typename Config>
void visit_config(Codec& root, Config& cfg) {
    root.field("nsamps_gulp", cfg.nsamps_gulp);
    root.field("verbosity", cfg.verbosity);
    root.field("async_io", cfg.async_io);
    root.table("input", [&](auto& t) {
        t.field("files", cfg.input.files);
        t.field("dada_key", cfg.input.dada_key);
        t.field("beam", cfg.input.beam);
    });
    root.table("device", [&](auto& t) {
        t.field("device", cfg.dedisp.device);
        t.field("device_id", cfg.dedisp.device_id);
        t.field("nthreads", cfg.dedisp.nthreads);
        t.field("memory_limit_mib", cfg.memory_limit_mib);
    });
    root.table("dedisp", [&](auto& t) {
        auto& d = cfg.dedisp;
        t.field("dm_min", d.dm_min);
        t.field("dm_max", d.dm_max);
        t.field("dm_pulse_width", d.dm_pulse_width);
        t.field("dm_max_snr_loss", d.dm_max_snr_loss);
        t.field("coherent_dm", d.coherent_dm);
        t.field("subband_max_snr_loss", d.subband_max_snr_loss);
    });
    root.table("search", [&](auto& t) {
        auto& s = cfg.search;
        t.field("boxcar_max", s.boxcar_max);
        t.field("wtsp", s.wtsp);
        t.field("use_trapezoid", s.use_trapezoid);
        t.field("detect_thresh", s.detect_thresh);
        t.field("peak_mode", s.peak_mode);
        t.field("max_candidates", s.max_candidates);
        t.field("max_cands_per_dm", s.max_cands_per_dm);
        t.field("max_pending_candidates", s.max_pending_candidates);
        t.field("cluster_mode", s.cluster_mode);
        t.field("cand_sep_time", s.cand_sep_time);
        t.field("cand_sep_filter", s.cand_sep_filter);
        t.field("cand_sep_dm", s.cand_sep_dm);
        t.field("cand_sep_dm_smear", s.cand_sep_dm_smear);
        t.field("subband_levels", s.subband_levels);
        t.field("waterfall_nbits", s.waterfall_nbits);
    });
    root.table("output", [&](auto& t) {
        t.field("output_dir", cfg.output.output_dir);
        t.field("beam", cfg.output.beam);
        t.field("per_gulp_files", cfg.output.per_gulp_files);
        t.field("provenance", cfg.output.provenance);
        t.field("cand_format", cfg.output.cand_format);
    });
    root.table("baseband", [&](auto& t) {
        t.field("sideband", cfg.baseband.sideband);
        t.field("freq_range", cfg.baseband.freq_range);
        t.field("tsamp", cfg.baseband.tsamp);
    });
    root.table("cutout", [&](auto& t) {
        auto& c = cfg.cutout;
        t.field("enabled", c.enabled);
        t.field("output_dir", c.output_dir);
        t.field("layout", c.layout);
        t.field("dtype", c.dtype);
        t.field("dmt_span", c.dmt_span);
        t.field("subband_mode", c.subband_mode);
        t.field("dmt_exact", c.dmt_exact);
        t.field("ntime", c.ntime);
        t.field("nfreq", c.nfreq);
        t.field("ndm", c.ndm);
        t.field("shard_size", c.shard_size);
        t.field("snr_min", c.snr_min);
        t.field("dm_min", c.dm_min);
        t.field("dm_max", c.dm_max);
        t.field("width_max", c.width_max);
        t.field("members_min", c.members_min);
        t.field("max_per_gulp", c.max_per_gulp);
        t.field("ring_mib", c.ring_mib);
    });
    root.table("rfi", [&](auto& r) {
        auto& rfi = cfg.rfi;
        r.field("baseline_length", cfg.baseline_length);
        r.field("zap_chans", rfi.zap_chans);
        r.field("zap_freqs", rfi.zap_freqs);
        r.field("fill", rfi.fill);
        r.field("zero_dm", rfi.zero_dm);
        r.field("zero_dm_degree", rfi.zero_dm_degree);
        r.field("mask_grow", rfi.mask_grow);
        r.bits("seed", rfi.seed);
        r.table("narrow", [&](auto& t) {
            t.field("enabled", rfi.narrow.enabled);
            t.field("threshold", rfi.narrow.threshold);
        });
        r.table("broad", [&](auto& t) {
            t.field("enabled", rfi.broad.enabled);
            t.field("threshold", rfi.broad.threshold);
            t.field("boxcar_max", rfi.broad.boxcar_max);
        });
        r.table("dropout", [&](auto& t) {
            t.field("enabled", rfi.dropout.enabled);
            t.field("min_std_fraction", rfi.dropout.min_std_fraction);
        });
        r.table("moments", [&](auto& t) {
            t.field("enabled", rfi.moments.enabled);
            t.field("threshold", rfi.moments.threshold);
            t.field("kurtosis_max", rfi.moments.kurtosis_max);
        });
        r.table("iqrm", [&](auto& t) {
            t.field("enabled", rfi.iqrm.enabled);
            t.field("threshold", rfi.iqrm.threshold);
        });
        r.table("kadane_channel", [&](auto& t) {
            t.field("enabled", rfi.kadane_channel.enabled);
            t.field("threshold", rfi.kadane_channel.threshold);
            t.field("min_duration", rfi.kadane_channel.min_duration);
        });
        r.table("kadane_spectrum", [&](auto& t) {
            auto& k = rfi.kadane_spectrum;
            t.field("enabled", k.enabled);
            t.field("threshold", k.threshold);
            t.field("min_bandwidth", k.min_bandwidth);
            t.field("whole_band_fraction", k.whole_band_fraction);
        });
    });
}

PipelineConfig parse_config(const toml::table& table) {
    PipelineConfig cfg;
    TomlReader reader(table, "");
    visit_config(reader, cfg);
    reader.reject_unknown();
    if (!cfg.input.dada_key.empty()) {
        (void)parse_dada_key(cfg.input.dada_key);
    }
    if (cfg.dedisp.nthreads < 1 || cfg.dedisp.nthreads > 65535) {
        throw std::invalid_argument(
            "[device].nthreads must be an integer in [1, 65535]");
    }
    if (cfg.dedisp.device_id < 0 || cfg.dedisp.device_id > 65535) {
        throw std::invalid_argument(
            "[device].device_id must be an integer in [0, 65535]");
    }
    if (cfg.search.subband_levels > SearchConfig::kMaxSubbandLevels) {
        throw std::invalid_argument(
            fmt::format("[search].subband_levels must be at most {}",
                        SearchConfig::kMaxSubbandLevels));
    }
    return cfg;
}

} // namespace

PipelineConfig PipelineConfig::from_toml(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error(
            fmt::format("Cannot open config file '{}'", path));
    }
    return from_toml_string(
        std::string(std::istreambuf_iterator<char>{input}, {}));
}
PipelineConfig PipelineConfig::from_toml_string(std::string_view text) {
    const auto table = toml::parse(text);
    validate_toml_literals(table, text);
    return parse_config(table);
}

std::string PipelineConfig::to_toml_string() const {
    toml::table table;
    TomlWriter writer(table);
    visit_config(writer, *this);
    std::ostringstream out;
    out << table;
    return out.str();
}

namespace {
// The checks shared by both modes (struct defaults always pass them).
void validate_shared(const PipelineConfig& cfg);
void validate_cutout(const CutoutConfig& cut);

// Intensity-only settings that differ from their defaults, by config name.
std::vector<std::string> intensity_settings_in_use(const PipelineConfig& cfg) {
    const PipelineConfig def;
    std::vector<std::string> used;
    const auto check = [&](bool differs, const char* name) {
        if (differs) {
            used.emplace_back(name);
        }
    };
    check(!cfg.input.dada_key.empty(), "dada_key");
    check(cfg.input.beam != def.input.beam, "input beam");
    check(cfg.dedisp.dm_pulse_width != def.dedisp.dm_pulse_width,
          "dm_pulse_width");
    check(cfg.dedisp.dm_max_snr_loss != def.dedisp.dm_max_snr_loss,
          "dm_max_snr_loss");
    check(cfg.dedisp.coherent_dm != def.dedisp.coherent_dm, "coherent_dm");
    check(cfg.dedisp.subband_max_snr_loss != def.dedisp.subband_max_snr_loss,
          "subband_max_snr_loss");
    check(cfg.search.use_trapezoid != def.search.use_trapezoid, "trapezoid");
    check(cfg.search.subband_levels != def.search.subband_levels,
          "subband_levels");
    check(cfg.search.waterfall_nbits != def.search.waterfall_nbits,
          "waterfall_nbits");
    check(cfg.output.per_gulp_files != def.output.per_gulp_files,
          "per_gulp_files");
    check(cfg.nsamps_gulp != def.nsamps_gulp, "nsamps_gulp");
    check(cfg.output.beam != def.output.beam, "output beam");
    check(!cfg.rfi.zap_chans.empty(), "zap_chans (use zap_freqs)");
    // The RFI view has no cells to fill or filter.
    check(cfg.rfi.fill != def.rfi.fill, "fill");
    check(cfg.rfi.zero_dm != def.rfi.zero_dm, "zero_dm");
    check(cfg.rfi.zero_dm_degree != def.rfi.zero_dm_degree, "zero_dm_degree");
    check(cfg.rfi.kadane_channel != def.rfi.kadane_channel, "kadane_channel");
    check(cfg.cutout != def.cutout, "cutout");
    return used;
}
} // namespace

void PipelineConfig::validate() const {
    validate_shared(*this);
    if (baseband != BasebandConfig{}) {
        throw std::invalid_argument(
            "[baseband] settings apply only to `frost baseband`");
    }
    validate_cutout(cutout);
}

void PipelineConfig::validate_baseband() const {
    validate_shared(*this);
    if (const auto used = intensity_settings_in_use(*this); !used.empty()) {
        throw std::invalid_argument(fmt::format(
            "frost baseband does not use {}; remove {} from the config",
            fmt::join(used, ", "), used.size() == 1 ? "it" : "them"));
    }
    if (input.files.empty()) {
        throw std::invalid_argument("frost baseband needs input files");
    }
    if (baseband.sideband == Sideband::kUnset) {
        throw std::invalid_argument(
            "frost baseband needs the sideband (upper or lower): GUPPI "
            "headers do not record it, and the wrong one searches noise");
    }
    if (!is_positive_finite(baseband.tsamp)) {
        throw std::invalid_argument(
            "frost baseband needs tsamp, the target time resolution in "
            "microseconds (a finite number > 0)");
    }
    if (baseband.freq_range) {
        const auto [lo, hi] = *baseband.freq_range;
        if (!is_finite(lo) || !is_finite(hi) || lo < 0.0 || !(hi > lo)) {
            throw std::invalid_argument(
                "baseband freq_range must be finite with 0 <= lo < hi MHz");
        }
    }
}

namespace {
void validate_shared(const PipelineConfig& cfg) {
    const auto& dedisp  = cfg.dedisp;
    const auto& search  = cfg.search;
    const auto positive = [](const float& v, const char* name) {
        if (!is_positive_finite(v)) {
            throw std::invalid_argument(
                fmt::format("{} must be a finite number > 0", name));
        }
    };
    if (!is_finite(dedisp.dm_min) || !is_finite(dedisp.dm_max) ||
        dedisp.dm_min < 0.0F || !(dedisp.dm_max > dedisp.dm_min)) {
        throw std::invalid_argument(
            "dm range must be finite with 0 <= dm_min < dm_max");
    }
    if (!is_positive_finite(dedisp.dm_max_snr_loss) ||
        !(dedisp.dm_max_snr_loss < 1.0F)) {
        throw std::invalid_argument("dm_max_snr_loss must be in (0, 1)");
    }
    if (!is_finite(dedisp.subband_max_snr_loss) ||
        dedisp.subband_max_snr_loss < 0.0F ||
        !(dedisp.subband_max_snr_loss < 1.0F)) {
        throw std::invalid_argument("subband_max_snr_loss must be in [0, 1)");
    }
    if (dedisp.coherent_dm && !is_finite(*dedisp.coherent_dm)) {
        throw std::invalid_argument("coherent_dm must be finite or auto");
    }
    for (const auto& file : cfg.input.files) {
        if (file.empty()) {
            throw std::invalid_argument("input file names must not be empty");
        }
    }
    if (cfg.memory_limit_mib >
        std::numeric_limits<SizeType>::max() / (SizeType{1} << 20U)) {
        throw std::invalid_argument("memory_limit_mib overflows byte count");
    }
    positive(dedisp.dm_pulse_width, "dm_pulse_width");
    if (dedisp.nthreads < 1) {
        throw std::invalid_argument("nthreads must be >= 1");
    }
    if (dedisp.device_id < 0) {
        throw std::invalid_argument("device_id must be >= 0");
    }
    if (search.max_candidates == 0 || search.max_cands_per_dm == 0) {
        throw std::invalid_argument(
            "max_candidates and max_cands_per_dm must be > 0");
    }
    (void)to_string(search.peak_mode);
    (void)to_string(cfg.output.cand_format);
    if (search.max_cands_per_dm > PipelineConfig::kMaxKeepBrightestPerDm) {
        throw std::invalid_argument(fmt::format(
            "max_cands_per_dm detections are kept in memory per plane and DM "
            "trial: it must be <= {} (for example 16)",
            PipelineConfig::kMaxKeepBrightestPerDm));
    }
    if (search.boxcar_max == 0 ||
        search.boxcar_max > PipelineConfig::kMaxBoxcar) {
        throw std::invalid_argument(fmt::format("boxcar_max must be in [1, {}]",
                                                PipelineConfig::kMaxBoxcar));
    }
    if (!is_finite(search.wtsp) || !(search.wtsp >= 1.0F)) {
        throw std::invalid_argument("wtsp must be a finite number >= 1");
    }
    positive(search.detect_thresh, "detect_thresh");
    if (!is_finite(search.cand_sep_dm_smear) ||
        search.cand_sep_dm_smear < 0.0F) {
        throw std::invalid_argument(
            "cand_sep_dm_smear must be a finite number >= 0");
    }
    if (search.subband_levels > SearchConfig::kMaxSubbandLevels) {
        throw std::invalid_argument(
            fmt::format("subband_levels must be at most {}",
                        SearchConfig::kMaxSubbandLevels));
    }
    if (search.waterfall_nbits != 8 && search.waterfall_nbits != 32) {
        throw std::invalid_argument("waterfall_nbits must be 8 or 32");
    }
    if (cfg.nsamps_gulp == 0 || cfg.nsamps_gulp > PipelineConfig::kMaxGulp) {
        throw std::invalid_argument(fmt::format(
            "nsamps_gulp must be in [1, {}]", PipelineConfig::kMaxGulp));
    }
    if (search.boxcar_max >= cfg.nsamps_gulp) {
        throw std::invalid_argument(
            "boxcar_max must be smaller than nsamps_gulp");
    }
    positive(cfg.baseline_length, "baseline_length");
    cfg.rfi.validate();
}

void validate_cutout(const CutoutConfig& cut) {
    (void)to_string(cut.layout);
    (void)to_string(cut.dtype);
    (void)to_string(cut.dmt_span);
    (void)to_string(cut.subband_mode);
    const auto axis = [](SizeType n, const char* name) {
        if (n < 16 || n > CutoutConfig::kMaxAxis) {
            throw std::invalid_argument(fmt::format(
                "cutout {} must be in [16, {}]", name, CutoutConfig::kMaxAxis));
        }
    };
    axis(cut.ntime, "ntime");
    axis(cut.nfreq, "nfreq");
    axis(cut.ndm, "ndm");
    if (cut.shard_size == 0 || cut.shard_size % CutoutConfig::kChunk != 0 ||
        cut.shard_size > (SizeType{1} << 24U)) {
        throw std::invalid_argument(
            fmt::format("cutout shard_size must be a multiple of {}, at most "
                        "2^24",
                        CutoutConfig::kChunk));
    }
    if (!is_finite(cut.snr_min) || !is_finite(cut.dm_min) ||
        !is_finite(cut.dm_max) || !is_finite(cut.width_max) ||
        cut.snr_min < 0.0F || cut.dm_min < 0.0 || cut.dm_max < 0.0 ||
        cut.width_max < 0.0 || (cut.dm_max > 0.0 && cut.dm_max < cut.dm_min)) {
        throw std::invalid_argument(
            "cutout snr_min, dm_min, dm_max and width_max must be finite, >= 0 "
            "and in order (dm_max / width_max 0: no limit)");
    }
    if (cut.dmt_exact && cut.dmt_span != DmtSpan::kFetch) {
        throw std::invalid_argument(
            "cutout dmt_exact applies to the fetch DM span only");
    }
    if (cut.ring_mib > std::numeric_limits<SizeType>::max() >> 20U) {
        throw std::invalid_argument("cutout ring_mib overflows byte count");
    }
}
} // namespace

} // namespace frost::config
