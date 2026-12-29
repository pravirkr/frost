#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <dmt/common/backend.hpp>
#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

namespace frost::output {

using config::CutoutConfig;

/** One beam of an observation, as the cutout files record it. */
struct CutoutBeam {
    int id           = 1; // its number in CutoutPlan::execute()
    double start_mjd = 0.0;
    std::string source_name;
    std::string raw_file;
    // Packed sexagesimal, as in sigproc headers (HHMMSS.s, DDMMSS.s).
    double src_raj  = 0.0;
    double src_dej  = 0.0;
    double az_start = 0.0;
    double za_start = 0.0;
};

/** The observation a run cuts out of, as the cutout files record it. */
struct CutoutObservation {
    // Stored channel order: channel 0's centre and the signed step, MHz.
    double fch1        = 0.0;
    double foff        = 0.0;
    double tsamp       = 0.0; // seconds
    SizeType nchans    = 0;
    double coherent_dm = 0.0;
    std::string telescope;
    int telescope_id  = 0;
    int machine_id    = 0;
    int barycentric   = 0;
    int pulsarcentric = 0;
    int nbeams        = 1; // of the receiver
    std::vector<CutoutBeam> beams;
    // Static channel mask in stored order, 1 = masked; empty: none.
    std::vector<uint8_t> static_mask;
    // Highest DM searched; 0 when unknown.
    double search_dm_max = 0.0;
    // The search covered sub-bands, so the full band is a third plane.
    bool subbands = false;
    // Write /data_zerodm_time (1D pre-zero-DM time series aligned to the
    // frequency-time window).
    bool has_zerodm = false;
    // The input is read through libhdf5, or arrives live and cannot wait for
    // the disk.
    bool hdf5_input = false;
    bool live       = false;

    /** Throws std::invalid_argument when there is no beam `id`. */
    [[nodiscard]] const CutoutBeam& beam(int id) const;
};

/** The observation of an open input under `cfg`, with its one beam. */
CutoutObservation make_cutout_observation(const psrio::BlockSource& source,
                                          const config::PipelineConfig& cfg);

/** Galactic longitude and latitude in degrees of a J2000 position. */
struct GalacticPosition {
    double longitude = 0.0;
    double latitude  = 0.0;
};
GalacticPosition galactic_position(double ra_deg, double dec_deg);

/** What a run cut out, and where the time went. */
struct CutoutStats {
    SizeType written = 0;
    // Candidates outside snr_min, dm_min, dm_max, width_max and members_min.
    SizeType skipped_filter = 0;
    // Beyond max_per_gulp, faintest first.
    SizeType skipped_limit = 0;
    // The data had left the ring, or (live input) the disk fell behind.
    SizeType dropped_evicted = 0;
    SizeType dropped_queue   = 0;
    SizeType files           = 0;
    SizeType samples_read    = 0; // `frost cutout` only
    double read_s            = 0.0;
    double rfi_s             = 0.0;
    double ring_s            = 0.0; // storing data and its pyramid
    double stage1_s          = 0.0; // dedispersion to sub-bands
    double stage2_s          = 0.0; // the DM-time plane
    double norm_s            = 0.0;
    double write_s           = 0.0;
    double wall_s            = 0.0;
    SizeType ring_bytes      = 0; // of the largest ring
    SizeType device_bytes    = 0;
};

/**
 * The recent cleaned data of one beam, with sums over 4, 16, ... 1024 samples
 * for wide pulses. Made by `CutoutPlan::make_ring()`. A running search stores
 * it in host memory as 8-bit codes.
 */
class CutoutRing {
public:
    class Impl;

    CutoutRing(CutoutRing&&) noexcept;
    CutoutRing& operator=(CutoutRing&&) noexcept;
    CutoutRing(const CutoutRing&)            = delete;
    CutoutRing& operator=(const CutoutRing&) = delete;
    ~CutoutRing();

    /** Stores `nsamps` new samples from `start`. `waterfall` is the
     * calibrated block the search reads: one row of equal length per channel,
     * lowest frequency first, unit noise. `mask` is in the same channel
     * order, 1 = good. A `start` that does not follow the last sample
     * forgets everything before it. */
    void push(SizeType start,
              SizeType nsamps,
              std::span<const float> waterfall,
              std::span<const uint8_t> mask);
    /** The same block as 8-bit codes 128 + 8 z. */
    void push_codes(SizeType start,
                    SizeType nsamps,
                    std::span<const uint8_t> codes,
                    std::span<const uint8_t> mask);
    /** Stores `series.size()` pre-zero-DM band-mean samples from `start`,
     * used to write `/data_zerodm_time` when `CutoutObservation::has_zerodm`
     * is set. */
    void push_zerodm(SizeType start, std::span<const float> series);
    [[nodiscard]] SizeType memory_bytes() const noexcept;

private:
    friend struct CutoutAccess;
    explicit CutoutRing(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

/**
 * Cuts candidates out of the data in a ring: dedispersed frequency-time and
 * DM-time planes, and for sub-band searches the full band as a third plane,
 * written to HDF5 as FETCH reads them (docs/user_guide/cutouts.md). One plan
 * serves every beam of an observation; each beam has its own ring. Not safe
 * for concurrent calls.
 */
class CutoutPlan {
public:
    /** `prefix` starts the file names in `cfg.output_dir`. A GPU `device`
     * dedisperses on that device. `async` writes the files on a thread of
     * their own. */
    CutoutPlan(const CutoutConfig& cfg,
               const CutoutObservation& obs,
               const std::string& prefix,
               dmt::Exec device,
               bool async);
    ~CutoutPlan();
    CutoutPlan(CutoutPlan&&) noexcept;
    CutoutPlan& operator=(CutoutPlan&&) noexcept;
    CutoutPlan(const CutoutPlan&)            = delete;
    CutoutPlan& operator=(const CutoutPlan&) = delete;

    /** A host ring for one beam of `cfg`'s search. `max_delay` is the
     * search's largest dispersion delay and `search_latency` the samples it
     * can lag behind its input. */
    [[nodiscard]] CutoutRing make_ring(const config::PipelineConfig& cfg,
                                       SizeType max_delay,
                                       SizeType search_latency) const;

    /** Cuts out `candidates` of `beam`, and earlier ones that were
     * waiting for data, as soon as `ring` holds all they need. `beam` is the
     * id of one of the observation's beams. */
    void execute(CutoutRing& ring,
                 std::span<const search::Giant> candidates,
                 int beam = 1);
    /** End of the beam's data: cuts out the waiting candidates, with what
     * lies past the end left blank. */
    void flush(CutoutRing& ring, int beam = 1);
    /** Writes everything and closes the files. Call once, after every beam
     * was flushed; without it the last file keeps its temporary name. */
    CutoutStats finish();

    /** Counts and times so far, of one beam or (-1) all. Times are of the
     * whole plan. */
    [[nodiscard]] CutoutStats stats(int beam = -1) const;

private:
    friend struct CutoutAccess;
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** Host memory that `cfg.cutout` adds to one beam's search at
 * `cfg.nsamps_gulp`: ring and batches. 0 when it is off. */
SizeType estimate_cutout_memory(const config::PipelineConfig& cfg,
                                const psrio::BlockSource& source);

/** Reads `.cand` files (cand_writer.hpp) as one list. Throws
 * std::invalid_argument naming the file and line of a malformed row. */
std::vector<search::Giant> read_candidates(std::span<const std::string> paths);

/** The settings of the search that wrote `path` (a `run.toml`), for cutting
 * out its candidates from the same input: RFI excision, gulp, baseline and
 * search range. Input, output, device and cutout settings are left at their
 * defaults. */
config::PipelineConfig read_provenance_config(const std::string& path);

/**
 * `frost cutout`: cuts `candidates` out of `source` in one pass over the
 * data they need, seeking over the rest. `cfg` gives the RFI excision, gulp
 * and device as for a search, and `cfg.cutout` the cutouts, which go to
 * `cfg.cutout.output_dir` or else `cfg.output.output_dir`.
 */
CutoutStats run_offline_cutouts(const config::PipelineConfig& user,
                                psrio::BlockSource& source,
                                std::span<const search::Giant> candidates,
                                bool gulp_is_default = false);

/** Table of the stage times of `stats`. */
std::string format_cutout_stats(const CutoutStats& stats);

} // namespace frost::output
