#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <psrio/digifil.hpp>
#include <psrio/formats/fbh5.hpp>
#include <psrio/formats/guppi/reader.hpp>
#include <psrio/formats/psrfits.hpp>
#include <psrio/open.hpp>
#ifdef FROST_ENABLE_PSRDADA
#include <psrio/formats/psrdada.hpp>
#endif
#include <psrio/formats/sigproc.hpp>
#include <spdlog/spdlog.h>

#include <frost/pipeline/input.hpp>

namespace frost::pipeline {

namespace {

// Pipeline checks this again for sources that never go through open_input.
void require_searchable(const psrio::BlockSource& source) {
    if (source.nifs() != 1) {
        throw std::invalid_argument(fmt::format(
            "frost: search reads one IF; this input has {}", source.nifs()));
    }
    if (source.nchans() == 0 || source.bytes_per_sample() == 0) {
        throw std::invalid_argument("frost: input has no frequency channels");
    }
    (void)to_data_type(source.sample_type());
}

// A search-mode file whose NSTOT ends rows before its last sub-integration
// (some backends write the planned or first-block count): psrio reads only
// NSTOT samples, so the rest would go unsearched without a word.
void warn_short_nstot(const std::vector<std::filesystem::path>& paths) {
    for (const auto& path : paths) {
        const psrio::formats::psrfits::SearchFile file(path);
        const auto rows  = file.nrows();
        const auto nsblk = file.subint_samples();
        if (rows < 2 || file.nsamples() >= (rows - 1) * nsblk)
            continue;
        spdlog::warn("{}: NSTOT is {} samples but the file holds {} "
                     "sub-integrations of {} ({} samples); only the first "
                     "{} ({:.1f} s) are read and searched. Fix NSTOT in the "
                     "file to search the rest",
                     path.string(), file.nsamples(), rows, nsblk, rows * nsblk,
                     file.nsamples(),
                     static_cast<double>(file.nsamples()) * file.tsamp());
    }
}

// What CohFDMT reads: complex, dual-polarisation voltages of one antenna in
// integer codes.
void require_coherent_searchable(const psrio::BasebandSource& source) {
    if (source.nants() != 1 || source.npol() != 2 || source.ndim() != 2) {
        throw std::invalid_argument(fmt::format(
            "frost baseband: needs complex dual-polarisation voltages from "
            "one antenna; this input has {} antenna(s), {} polarisation(s), "
            "{} component(s)",
            source.nants(), source.npol(), source.ndim()));
    }
    const int nbit = source.nbit();
    if (nbit != 2 && nbit != 4 && nbit != 8) {
        throw std::invalid_argument(fmt::format(
            "frost baseband: needs 2, 4 or 8-bit samples; this input has {}",
            nbit));
    }
    if (source.nchan() == 0 || !(source.tsamp() > 0.0) ||
        source.foff() == 0.0) {
        throw std::invalid_argument(
            "frost baseband: input has no subbands, sampling time or "
            "subband width");
    }
}

} // namespace

psrio::BasebandSource
open_baseband_input(const config::InputConfig& input,
                    const config::BasebandConfig& baseband) {
    if (input.files.empty()) {
        throw std::invalid_argument("frost baseband: pass input files");
    }
    std::vector<std::filesystem::path> paths(input.files.begin(),
                                             input.files.end());
    psrio::BasebandOpenOptions options;
    if (baseband.freq_range) {
        options.freq_range_mhz =
            std::pair{baseband.freq_range->lo, baseband.freq_range->hi};
    }
    auto set = psrio::formats::guppi::GuppiSet::open(paths, options);
    // A GuppiSet is a BasebandSource; move it as one rather than wrapping it.
    psrio::BasebandSource source(static_cast<psrio::BasebandSource&&>(set));
    require_coherent_searchable(source);
    return source;
}

psrio::BlockSource open_input(const config::InputConfig& input) {
    const bool have_file = !input.files.empty();
    const bool have_dada = !input.dada_key.empty();
    if (have_file == have_dada) {
        throw std::invalid_argument(
            "frost: pass input files or a PSRDADA key, not both or neither");
    }

    if (have_dada) {
        const auto key = config::parse_dada_key(input.dada_key);
#ifdef FROST_ENABLE_PSRDADA
        psrio::formats::psrdada::RingReader reader(key);
        reader.set_fswap(input.fswap);
        psrio::BlockSource source(std::move(reader));
        require_searchable(source);
        return source;
#else
        (void)key;
        throw std::runtime_error(
            "frost: built without PSRDADA support (FROST_WITH_PSRDADA=OFF)");
#endif
    }

    std::vector<std::filesystem::path> paths(input.files.begin(),
                                             input.files.end());
    if (psrio::formats::fbh5::is_hdf5_filterbank(paths.front())) {
        if (paths.size() != 1) {
            throw std::invalid_argument(
                "frost: an HDF5 filterbank is searched on its own, not "
                "joined with other files");
        }
        psrio::formats::fbh5::FilterbankFile reader(paths.front(), input.beam);
        reader.set_fswap(input.fswap);
        psrio::BlockSource source(std::move(reader));
        require_searchable(source);
        return source;
    }

    if (psrio::formats::psrfits::is_search_path(paths.front())) {
        warn_short_nstot(paths);
        // Calibrated, weighted Stokes I (the reader's default decoding).
        psrio::BlockSource stream{psrio::formats::psrfits::SearchStream(paths)};
        if (input.psrfits_nbits == 32) {
            stream.set_fswap(input.fswap);
            require_searchable(stream);
            return stream;
        }
        // 8-bit requantisation on read, as `psrio digifil -b 8`: the default
        // RFI path then runs on a GPU and host buffers are a quarter of the
        // float32 size.
        psrio::digifil::Config digifil;
        digifil.nbits        = 8;
        digifil.rescale_clip = input.psrfits_rescale_clip;
        psrio::digifil::Source requantised(std::move(stream), digifil);
        requantised.set_fswap(input.fswap);
        psrio::BlockSource source(std::move(requantised));
        require_searchable(source);
        return source;
    }

    // One sigproc file, or contiguous ones joined in start-time order.
    psrio::BlockSource source = psrio::open_block_source(paths);
    source.set_fswap(input.fswap);
    require_searchable(source);
    return source;
}

} // namespace frost::pipeline
