#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include <frost/common/numeric.hpp>
#include <frost/prepare/rfi.hpp>

#include "lib/internal/rfi_shared.hpp"

namespace frost::prepare::rfi {

void RfiConfig::validate() const {
    const auto positive = [](const float& value, const char* name) {
        if (!is_positive_finite(value)) {
            throw std::invalid_argument(
                fmt::format("rfi.{} must be finite and > 0", name));
        }
    };
    const auto nonnegative = [](const float& value, const char* name) {
        if (!is_finite(value) || value < 0.0F) {
            throw std::invalid_argument(
                fmt::format("rfi.{} must be finite and >= 0", name));
        }
    };
    const auto fraction = [](const float& value, const char* name) {
        if (!is_finite(value) || value < 0.0F || value > 1.0F) {
            throw std::invalid_argument(
                fmt::format("rfi.{} must be finite and in [0, 1]", name));
        }
    };
    positive(narrow.threshold, "narrow.threshold");
    positive(broad.threshold, "broad.threshold");
    positive(moments.threshold, "moments.threshold");
    positive(iqrm.threshold, "iqrm.threshold");
    positive(kadane_channel.threshold, "kadane_channel.threshold");
    positive(kadane_spectrum.threshold, "kadane_spectrum.threshold");
    nonnegative(moments.kurtosis_max, "moments.kurtosis_max");
    nonnegative(kadane_channel.min_duration, "kadane_channel.min_duration");
    nonnegative(kadane_spectrum.min_bandwidth, "kadane_spectrum.min_bandwidth");
    fraction(dropout.min_std_fraction, "dropout.min_std_fraction");
    fraction(kadane_spectrum.whole_band_fraction,
             "kadane_spectrum.whole_band_fraction");
    if (broad.boxcar_max == 0) {
        throw std::invalid_argument("rfi.broad.boxcar_max must be >= 1");
    }
    for (const auto& range : zap_chans) {
        if (range.start > range.end) {
            throw std::invalid_argument(
                "rfi.zap_chans ranges need start <= end");
        }
    }
    for (const auto& range : zap_freqs) {
        if (!is_finite(range.lo) || !is_finite(range.hi) ||
            range.lo > range.hi) {
            throw std::invalid_argument(
                "rfi.zap_freqs ranges must be finite with lo <= hi");
        }
    }
    switch (fill) {
    case FillMode::kNeighbour:
    case FillMode::kMean:
    case FillMode::kNoise:
        break;
    default:
        throw std::invalid_argument("Invalid rfi.fill");
    }
    switch (zero_dm) {
    case ZeroDMMode::kOff:
    case ZeroDMMode::kSubtract:
    case ZeroDMMode::kZdot:
    case ZeroDMMode::kPoly:
        break;
    default:
        throw std::invalid_argument("Invalid rfi.zero_dm");
    }
    if (zero_dm_degree > kMaxZeroDmDegree) {
        throw std::invalid_argument(
            fmt::format("rfi.zero_dm_degree must be <= {}", kMaxZeroDmDegree));
    }
}

std::vector<ChannelRange> read_kill_file(const std::filesystem::path& path,
                                         SizeType nchans) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(
            fmt::format("cannot read kill file {}", path.string()));
    }
    std::vector<ChannelRange> killed;
    SizeType channel = 0;
    std::string line;
    for (SizeType number = 1; std::getline(in, line); ++number) {
        std::string_view text(line);
        if (const auto hash = text.find('#'); hash != std::string_view::npos) {
            text = text.substr(0, hash);
        }
        constexpr std::string_view kSpace = " \t\r\f\v";
        const auto first                  = text.find_first_not_of(kSpace);
        if (first == std::string_view::npos) {
            continue;
        }
        text = text.substr(first, text.find_last_not_of(kSpace) - first + 1);
        if (text != "0" && text != "1") {
            throw std::invalid_argument(fmt::format(
                "kill file {} line {}: expected 0 (kill) or 1 (keep), got "
                "'{}'",
                path.string(), number, text));
        }
        if (channel == nchans) {
            throw std::invalid_argument(
                fmt::format("kill file {} has more than {} channel entries",
                            path.string(), nchans));
        }
        if (text == "0") {
            if (!killed.empty() && killed.back().end + 1 == channel) {
                killed.back().end = channel;
            } else {
                killed.push_back({channel, channel});
            }
        }
        ++channel;
    }
    if (in.bad()) {
        throw std::runtime_error(
            fmt::format("error reading kill file {}", path.string()));
    }
    if (channel != nchans) {
        throw std::invalid_argument(
            fmt::format("kill file {} has {} channel entries; the input has {}",
                        path.string(), channel, nchans));
    }
    return killed;
}

namespace {
void validate_layout(const BlockLayout& layout, float baseline_length) {
    if (layout.nchans == 0 || layout.max_nsamps == 0) {
        throw std::invalid_argument("RFI: nchans and max_nsamps must be > 0");
    }
    const auto width = static_cast<SizeType>(bits_of(layout.dtype));
    if (width == 0) {
        throw std::invalid_argument("RFI: invalid sample type");
    }
    constexpr auto kMax = std::numeric_limits<SizeType>::max();
    if (layout.nchans > kMax / width ||
        layout.nchans > (kMax / sizeof(float)) / layout.max_nsamps) {
        throw std::invalid_argument(
            "RFI: packed or normalized block geometry overflows");
    }
    if ((layout.nchans * width) % 8 != 0) {
        throw std::invalid_argument(
            "RFI: each time sample must be a whole number of bytes");
    }
    if (!is_positive_finite(layout.tsamp) ||
        !is_positive_finite(baseline_length)) {
        throw std::invalid_argument(
            "RFI: tsamp and baseline_length must be finite and > 0");
    }
    if (!is_finite(layout.f0) || !is_finite(layout.df)) {
        throw std::invalid_argument("RFI: f0 and df must be finite");
    }
    // Compare before dividing: finite metadata can still imply a sample
    // count outside SizeType. Dividing the float baseline by kMax is safe
    // in double and avoids overflowing either baseline/tsamp or kMax*tsamp.
    if (layout.tsamp <=
        static_cast<double>(baseline_length) / static_cast<double>(kMax)) {
        throw std::invalid_argument(
            "RFI: baseline sample count is not representable");
    }
}
} // namespace

void detail::validate_cleaner(const RfiConfig& cfg,
                              const BlockLayout& layout,
                              float baseline_length) {
    cfg.validate();
    validate_layout(layout, baseline_length);
    if ((cfg.zero_dm != ZeroDMMode::kOff || cfg.equalize) &&
        !is_floating(layout.dtype) && bits_of(layout.dtype) < 8) {
        throw std::invalid_argument(
            "RFI: zero_dm and equalize need >= 8-bit data");
    }
    if ((cfg.kadane_spectrum.enabled || !cfg.zap_freqs.empty()) &&
        layout.df == 0.0) {
        throw std::invalid_argument("RFI: zap_freqs and kadane_spectrum need "
                                    "the channel spacing (df)");
    }
}

void detail::validate_float_samples(std::span<const uint8_t> bytes,
                                    SizeType nchans) {
    const SizeType count = bytes.size() / sizeof(std::uint32_t);
    SizeType first_bad   = count;
#pragma omp parallel for reduction(min : first_bad) schedule(static)
    for (SizeType i = 0; i < count; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, bytes.data() + (i * sizeof(bits)), sizeof(bits));
        if (!is_finite_bits(bits)) {
            first_bad = std::min(first_bad, i);
        }
    }
    if (first_bad != count) {
        throw std::invalid_argument(fmt::format(
            "RFI: non-finite float32 input at sample {}, channel {}",
            first_bad / nchans, first_bad % nchans));
    }
}

} // namespace frost::prepare::rfi
