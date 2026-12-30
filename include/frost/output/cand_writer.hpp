#pragma once

#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

namespace frost::output {

/** Observation metadata used by `CandWriter` when writing extended `.cand`
 * files (`config::CandFormat::kExtended`). Unused in `kStandard` mode. */
struct CandFormatMeta {
    config::CandFormat format = config::CandFormat::kStandard;
    double start_mjd          = 0.0;
    // Upper edge of the highest frequency channel (MHz), for `mjd_top`.
    double f_top_mhz = 0.0;
    // Total channel count of the observation, for `subband_level`.
    SizeType nchans = 0;
};

/**
 * Writes single-pulse candidates to a tab-separated `.cand` file whose
 * first nine columns follow the widely used single-pulse candidate layout
 * for downstream tools, followed by fourteen frost columns:
 *
 *   snr  samp_idx  time  filter_idx  dm_idx  dm  members  begin  end
 *   f_low  f_high  chan_begin  chan_end
 *   snr_best  chan_begin_best  chan_end_best  n_extents
 *   samp_idx_best  time_best  dm_best  width_best  f_low_best  f_high_best
 *
 * Columns 10-13 are the frequency
 * and original-channel extent of the band the candidate was found in, so
 * a sub-band hit is distinguishable from a full-band hit. Columns 14-17
 * report the strongest sub-band row folded into this one by the sub-band
 * dedup (its S/N and channel extent) and how many distinct extents were
 * merged; without dedup they repeat the row's own S/N and extent, and 1.
 * DMs are written with six decimals.
 * Columns 18-23 preserve the strongest member's own coordinates, without
 * shifting its timestamp to the representative's frequency plane. Width
 * is in samples. Without dedup these repeat the representative's location.
 */
class CandWriter {
public:
    enum class OpenMode : uint8_t { kTruncate, kAppend };

    /** `dt` is the sampling interval in seconds, used to derive the
     * `time` column from `samp_idx` (`t0 + samp_idx * dt`; `t0` is the time
     * of sample 0 from the start of the input, 0 for intensity data).
     * Creates missing parent directories and throws `std::runtime_error` if
     * the file cannot be opened; `write` throws if the stream fails (e.g.
     * disk full). */
    CandWriter(const std::filesystem::path& path,
               double dt,
               OpenMode mode       = OpenMode::kTruncate,
               double t0           = 0.0,
               CandFormatMeta meta = {});

    /**
     * Appends one row per candidate; does not truncate between calls,
     * so repeated calls accumulate candidates across gulps.
     * `first_samp_idx` offsets every sample-index column (samp_idx/
     * begin/end/samp_idx_best) -- e.g. to a running global sample counter
     * across gulps.
     */
    void write(std::span<const search::Giant> candidates,
               SizeType first_samp_idx = 0);

private:
    std::ofstream m_file;
    double m_dt;
    double m_t0;
    CandFormatMeta m_meta;
};

/** Per-gulp candidate file name, `YYYY-MM-DD-HH:MM:SS_BB.cand`
 * (`utc` rendered in UTC, `beam` 1-based and zero-padded to 2 digits). */
std::string cand_filename(std::time_t utc, SizeType beam);

/** One parsed row of a `.cand` file (standard 23-column or extended
 * 27-column layout). */
struct CandRecord {
    search::Giant giant{};
    double time_s      = 0.0; // column 3 (`time`, seconds)
    double time_best_s = 0.0; // column 19 (`time_best`, seconds)
    // Exact first 23 tab-separated columns from the input line.
    std::string standard_line;
};

/** Parses one `.cand` file (23-column standard or 27-column extended,
 * skipping empty lines and `#` comments). Throws `std::invalid_argument`
 * if the file cannot be opened or any row is malformed. */
std::vector<CandRecord> read_cand_records(const std::filesystem::path& path);

/** Infers the sampling interval (seconds) from a `.cand` file's parsed rows
 * using `(time, samp_idx)` pairs. Returns 0 if no positive interval can be
 * inferred (for example an empty file or a single row at sample 0). */
double infer_cand_tsamp(std::span<const CandRecord> records) noexcept;

} // namespace frost::output
