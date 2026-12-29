#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <dmt/common/backend.hpp>
#include <dmt/common/candidate.hpp>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/search/clustering.hpp>

namespace frost::config {

// Defaults follow a conventional single-pulse search setup: 262144-sample
// gulps, doubling boxcar widths, narrow- and broad-band excision and
// trial-count clustering tolerances.

struct InputConfig {
    // Input files in time order: one or more contiguous sigproc `.fil`
    // files, one or more contiguous search-mode PSRFITS files (`.sf`,
    // `.fits`, `.sfits`), or one Breakthrough Listen HDF5 filterbank
    // (`.h5` / `.hdf5`). Empty when the input is a PSRDADA ring.
    std::vector<std::string> files;
    // Hex PSRDADA ring-buffer key (no 0x required). Empty when the input
    // is a file. Mutually exclusive with `files`.
    std::string dada_key;
    // 0-based beam/IF index for a multi-beam HDF5 filterbank; ignored for
    // other inputs. 0 reads the first beam.
    SizeType beam                             = 0;
    bool operator==(const InputConfig&) const = default;
};

// Every RFI strategy and its switch; see prepare/rfi.hpp and docs/rfi.md.
using prepare::rfi::RfiConfig;

// nchans/dt/f0/df are intentionally absent here: they come from the
// psrio block source at runtime, from the input file rather than a config
// file.
struct DedispConfig {
    float dm_min         = 0.0F;
    float dm_max         = 1000.0F;
    float dm_pulse_width = 40.0F; // microseconds
    // Trial spacing: a loss in (0, 1) uses dmt's generate_dm_grid(),
    // keeping a pulse halfway between two trials at 1 - loss of its S/N
    // (which models `coherent_dm`). 0.10 is provisional until calibrated
    // with injections.
    float dm_max_snr_loss = 0.10F;
    // DM the channels were coherently dedispersed to (pc cm^-3); 0 for
    // ordinary filterbank data. Empty: read it from the input (PSRFITS
    // CHAN_DM, sigproc refdm), 0 when the input records none.
    std::optional<float> coherent_dm = 0.0F;
    // Sub-band searches (subband_levels > 0): 0 searches every sub-band
    // trial the tree computes; a loss in (0, 1) searches only the trials
    // dmt's grid needs at that loss in each sub-band.
    float subband_max_snr_loss = 0.0F;
    // FDMT execution backend. Writes float32; adaptive DM scrunching is
    // not used. `nthreads` is the OpenMP thread count on CPU (default 1,
    // superseding OMP_NUM_THREADS; ignored and fixed to 1 on cuda/hip).
    // `device_id` is the GPU ordinal for cuda/hip (default 0; ignored on CPU).
    dmt::Backend device                        = dmt::Backend::kCPU;
    int nthreads                               = 1;
    int device_id                              = 0;
    bool operator==(const DedispConfig&) const = default;
};

struct SearchConfig {
    SizeType boxcar_max = 4096;
    // Width spacing: 2 doubles the width, 1 searches every integer width,
    // 1.5 is a geometric compromise.
    float wtsp = 2.0F;
    // Search widths >= 3 with dmt's trapezoid (half-weight edges of
    // (W + 1) / 4 samples) instead of the boxcar. The analytical noise
    // model includes the taper; it helps pulses off the sample grid or with
    // soft edges, and costs about 5% S/N on aligned flat pulses.
    bool use_trapezoid = false;
    dmt::PeakFindingMode peak_mode =
        dmt::PeakFindingMode::kContiguousPeakPerWidth;
    SizeType max_candidates = 131'072;
    // The brightest are kept per plane and DM trial (at most 1024), then per
    // call.
    SizeType max_cands_per_dm = 16;
    // Retained members of unfinished clusters, not just their winners.
    // 0 uses max_candidates, capped at 1048576. Exceeding the carry bound
    // fails explicitly.
    SizeType max_pending_candidates = 0;
    float detect_thresh             = 6.0F;
    SizeType cand_sep_time          = 3;
    SizeType cand_sep_filter        = 6;
    SizeType cand_sep_dm            = 200;
    // Physical DM tolerance for clustering and sub-band dedup, in boxcar
    // widths of dispersive smearing across the band. Beyond adjacent trials
    // two giants share a cluster only within that DM distance, so a fine
    // trial grid cannot make `cand_sep_dm` span everything. 0 uses the
    // trial count only.
    float cand_sep_dm_smear = 8.0F;
    // Clustering before writing (`search::ClusterMode`), on time, DM trial
    // and width within each FDMT plane (highest S/N), then of nested
    // sub-band extents along the DM curve (widest channel extent). kChain:
    // friends-of-friends. kSeeded: the brightest unassigned detection claims
    // those coincident with it, with the same tolerances; it never chains,
    // so the pulses of a bright periodic source stay apart. kOff writes
    // every detection.
    search::ClusterMode cluster_mode = search::ClusterMode::kChain;
    // Depth 0 is full band only; depth d also searches every depth up to d,
    // each with 2^k tree bands and the 2^k - 1 staggered bands across their
    // boundaries (depth 1: 4 planes; 2: 11; 3: 26; 4: 57). The deepest
    // allowed depth depends on the channel count (checked with the plan).
    SizeType subband_levels                     = 0;
    static constexpr SizeType kMaxSubbandLevels = 16;
    // Bits per sample of the calibrated waterfall FDMTBoxcar searches: 32
    // (float) or 8 (codes 128 + 8 z, clipped; a quarter of the memory, for
    // small GPUs, at about 0.1% S/N).
    SizeType waterfall_nbits                   = 32;
    bool operator==(const SearchConfig&) const = default;
};

// Spectral sense within each recorded baseband subband. Headers do not
// record it (GBT Breakthrough Listen GUPPI is lower sideband), so a
// baseband search must be told; kUnset is refused there.
enum class Sideband : uint8_t { kUnset, kUpper, kLower };

// `frost baseband`'s --boxcar-max when neither the command line nor the
// configuration file sets search.boxcar_max (docs/decisions.md). The
// subcommand also turns on the moments and IQRM channel strategies unless
// the configuration file sets them.
inline constexpr SizeType kBasebandBoxcarMax = 128;

// Settings read only by `frost baseband` (coherent search of raw voltages
// with dmt's CohFDMTBoxcar). In an intensity run they keep their defaults.
struct BasebandConfig {
    // Required: upper or lower sideband.
    Sideband sideband = Sideband::kUnset;
    // Keep only the subbands whose centre frequency lies in [lo, hi] MHz
    // (empty keeps every subband). Empty receiver roll-off subbands cost
    // read, memory and search time for nothing.
    std::optional<prepare::rfi::FrequencyRange> freq_range;
    // Required: target time resolution of the search in microseconds. dmt
    // rounds it to n_p subband samples (n_p 2,3,5,7-smooth); the plan's
    // channel count is n_p per subband.
    float tsamp                                  = 0.0F;
    bool operator==(const BasebandConfig&) const = default;
};

/** Column layout of `.cand` files written by `CandWriter`. */
enum class CandFormat : uint8_t {
    kStandard, // 23 tab-separated columns, no header
    kExtended, // # column header plus mjd_top, width_s, bw_best_mhz,
               // subband_level
};

struct OutputConfig {
    std::string output_dir = ".";
    // 1-based beam number for output naming; 0 takes it from the input.
    SizeType beam = 0;
    // false: one `candidates.cand` per run. true: one
    // `<gulp start UTC>_<beam>.cand` per gulp.
    bool per_gulp_files                        = false;
    bool provenance                            = false;
    CandFormat cand_format                     = CandFormat::kStandard;
    bool operator==(const OutputConfig&) const = default;
};

/** Files the cutout writer makes. */
enum class CutoutLayout : uint8_t {
    kConsolidated, // shards of many candidates, one row each
    kPerCandidate, // one FETCH-style file per candidate
};
/** Pixel type of the cutout planes in the file. */
enum class CutoutDtype : uint8_t { kFloat32, kFloat16 };
/** DM axis of the DM-time plane. */
enum class DmtSpan : uint8_t {
    kZoomed, // the bow-tie around the candidate's DM
    kFetch,  // 0 to twice the candidate's DM
};
/** Bands cut out for a candidate found in a sub-band. */
enum class CutoutSubbandMode : uint8_t {
    kBestFull, // its own band, and the full band as a third plane
    kBest,     // its own band only
    kFull,     // the full band only
};

// Cutouts of the candidates (`frost --cutouts`, `frost cutout`): dedispersed
// frequency-time and DM-time planes in HDF5; see output/cutout.hpp.
struct CutoutConfig {
    bool enabled = false; // of the running search
    // Directory of the cutout files; empty takes the output directory.
    std::string output_dir;
    CutoutLayout layout            = CutoutLayout::kConsolidated;
    CutoutDtype dtype              = CutoutDtype::kFloat32;
    DmtSpan dmt_span               = DmtSpan::kZoomed;
    CutoutSubbandMode subband_mode = CutoutSubbandMode::kBestFull;
    // kFetch only: gather every channel at every DM instead of using a
    // coarser time bin for a long sweep. Slow.
    bool dmt_exact = false;
    // Plane shapes. FETCH reads 256 x 256.
    SizeType ntime = 256;
    SizeType nfreq = 256;
    SizeType ndm   = 256;
    // Candidates per consolidated file, a multiple of kChunk.
    SizeType shard_size = 24576;
    // Candidates cut out: S/N, DM, width and cluster member count. A dm_max,
    // width_max or members_min of 0 sets no limit; width_max is in
    // milliseconds.
    float snr_min        = 0.0F;
    double dm_min        = 0.0;
    double dm_max        = 0.0;
    double width_max     = 30.0;
    SizeType members_min = 0;
    // Running search: the brightest candidates cut out per gulp (0: all).
    SizeType max_per_gulp = 0;
    // Running search: host memory for the recent data of each beam, MiB;
    // 0 sizes it for the slowest candidate the search can report.
    SizeType ring_mib = 0;

    // Candidates per HDF5 chunk, and per batch.
    static constexpr SizeType kChunk           = 32;
    static constexpr SizeType kMaxAxis         = 1024;
    bool operator==(const CutoutConfig&) const = default;
};

struct PipelineConfig {
    InputConfig input;
    RfiConfig rfi;
    DedispConfig dedisp;
    SearchConfig search;
    OutputConfig output;
    BasebandConfig baseband;
    CutoutConfig cutout;
    // MiB, applied to host RAM on CPU or device memory on GPU; 0 is automatic.
    SizeType memory_limit_mib = 0;
    SizeType nsamps_gulp      = 262144;
    float baseline_length     = 2.0F; // seconds
    // 0 warnings; 1 plan, a line per gulp and the stage times; 2+ details
    int verbosity = 0;
    // Read the next gulp on a side thread while the current one is searched.
    // One beam stays serial through FDMT; this only hides read latency.
    bool async_io = true;

    /** Loads a `PipelineConfig` from a TOML file (see the [input]/[device]/
     * [rfi]/[rfi.<strategy>]/[dedisp]/[search]/[output]/[baseband]/[cutout]
     * tables and the top-level nsamps_gulp/verbosity/async_io keys). Fields
     * absent from the file keep their struct defaults above. Unknown keys and
     * wrong-typed or negative values throw. */
    static PipelineConfig from_toml(const std::string& path);
    static PipelineConfig from_toml_string(std::string_view text);

    /** Complete canonical TOML, including defaults and CLI overrides. */
    [[nodiscard]] std::string to_toml_string() const;

    /** Throws `std::invalid_argument` for values that would hang, crash or
     * silently misbehave downstream (non-finite numbers, invalid
     * `dm_max_snr_loss`, `boxcar_max >= nsamps_gulp`, ...). `from_toml` does
     * not call it, so a loaded file can still be overridden by the CLI first;
     * `frost` and `Pipeline` both do. Unknown TOML keys and wrong-typed values
     * are rejected earlier, in `from_toml`. */
    void validate() const;

    /** The checks of `validate()` for `frost baseband`: the [baseband]
     * settings must be complete and valid, and every intensity-only
     * setting (nsamps_gulp, sub-band search, 8-bit waterfall, trapezoids,
     * PSRFITS/PSRDADA input, DM-grid tolerances, channel zaps, per-gulp
     * files, cell-level RFI fills and filters) must keep its default, so a
     * config file cannot set one that the baseband search would silently
     * ignore. `validate()` refuses a non-default [baseband] in turn. */
    void validate_baseband() const;

    // Sanity ceilings that keep size arithmetic far from SizeType overflow.
    static constexpr SizeType kMaxBoxcar = 4096;
    static constexpr SizeType kMaxGulp   = SizeType{1} << 31U;
    // dmt's per-row store of the brightest detections.
    static constexpr SizeType kMaxKeepBrightestPerDm = 1024;
    bool operator==(const PipelineConfig&) const     = default;
};

/** Parse/format the baseband sideband ("upper", "lower"). */
Sideband sideband_from_string(std::string_view s);
std::string to_string(Sideband sideband);

/** Parses a PSRDADA shared-memory key (`dada`, `0xdada`). */
std::uint32_t parse_dada_key(std::string_view text);

dmt::PeakFindingMode peak_mode_from_string(std::string_view s);
std::string to_string(dmt::PeakFindingMode mode);

/** Parse/format the clustering mode ("off", "chain", "seeded"). */
search::ClusterMode cluster_mode_from_string(std::string_view s);
std::string to_string(search::ClusterMode mode);

/** Parse/format the candidate file format ("standard", "extended"). */
CandFormat cand_format_from_string(std::string_view s);
std::string to_string(CandFormat format);

/** Parse/format the cutout enums by their config names ("consolidated",
 * "per-candidate"; "fp32", "fp16"; "zoomed", "fetch"; "best-full", "best",
 * "full"). */
CutoutLayout cutout_layout_from_string(std::string_view s);
CutoutDtype cutout_dtype_from_string(std::string_view s);
DmtSpan dmt_span_from_string(std::string_view s);
CutoutSubbandMode cutout_subband_mode_from_string(std::string_view s);
std::string to_string(CutoutLayout layout);
std::string to_string(CutoutDtype dtype);
std::string to_string(DmtSpan span);
std::string to_string(CutoutSubbandMode mode);

/** Parse/format the RFI enums by their config names ("neighbour", "mean",
 * "noise"; "off", "subtract", "zdot", "poly"). */
prepare::rfi::FillMode fill_mode_from_string(std::string_view s);
prepare::rfi::ZeroDMMode zero_dm_from_string(std::string_view s);
std::string to_string(prepare::rfi::FillMode mode);
std::string to_string(prepare::rfi::ZeroDMMode mode);

} // namespace frost::config
