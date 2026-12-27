#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <ascii_header.h>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <ipcbuf.h>
#include <ipcio.h>
#include <psrio/block_source.hpp>
#include <psrio/formats/psrdada.hpp>
#include <unistd.h>

#include <frost/common/config.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/cand_reader.hpp"
#include "support/temp_dir.hpp"

using frost::SizeType;
using psrio::formats::psrdada::RingReader;

namespace {

void set_header(char* header, const char* key, const char* fmt, auto value) {
    if (ascii_header_set(header, key, fmt, value) < 0) {
        throw std::runtime_error(std::string("ascii_header_set failed for ") +
                                 key);
    }
}

class RingPair {
public:
    RingPair(const RingPair&)            = delete;
    RingPair& operator=(const RingPair&) = delete;

    RingPair(RingPair&& other) noexcept
        : m_key(other.m_key),
          m_header(other.m_header),
          m_data(other.m_data),
          m_header_bufsz(other.m_header_bufsz),
          m_live(other.m_live) {
        other.m_live = false;
    }

    RingPair& operator=(RingPair&&) = delete;

    ~RingPair() {
        if (!m_live) {
            return;
        }
        ipcio_destroy(&m_data);
        ipcbuf_destroy(&m_header);
    }

    static RingPair create(SizeType data_bytes) {
        const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
        const uint64_t header_bufsz = page;
        const uint64_t pages =
            data_bytes == 0
                ? 4
                : ((static_cast<uint64_t>(data_bytes) + page - 1) / page) + 2;
        std::mt19937 rng{std::random_device{}()};
        std::uniform_int_distribution<int> dist(0x1000, 0x7ffe);
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto key  = static_cast<key_t>(dist(rng) & ~1);
            ipcbuf_t header = IPCBUF_INIT;
            ipcio_t data    = IPCIO_INIT;
            if (ipcbuf_create(&header, key + 1, 4, header_bufsz, 1) < 0) {
                continue;
            }
            if (ipcio_create(&data, key, pages, page, 1) < 0) {
                ipcbuf_destroy(&header);
                continue;
            }
            return RingPair(key, header, data, header_bufsz);
        }
        throw std::runtime_error("could not create a PSRDADA ring");
    }

    key_t key() const { return m_key; }

    void write_header(const std::function<void(char*)>& fill) {
        ipcbuf_t writer = IPCBUF_INIT;
        if (ipcbuf_connect(&writer, m_key + 1) < 0) {
            throw std::runtime_error("header connect failed");
        }
        struct Disconnect {
            ipcbuf_t* buf;
            ~Disconnect() { ipcbuf_disconnect(buf); }
        } disconnect{&writer};

        if (ipcbuf_lock_write(&writer) < 0) {
            throw std::runtime_error("header lock_write failed");
        }
        char* buf = ipcbuf_get_next_write(&writer);
        if (buf == nullptr) {
            throw std::runtime_error("header get_next_write failed");
        }
        std::memset(buf, 0, static_cast<std::size_t>(m_header_bufsz));
        fill(buf);
        if (ipcbuf_mark_filled(&writer, m_header_bufsz) < 0) {
            throw std::runtime_error("header mark_filled failed");
        }
        if (ipcbuf_unlock_write(&writer) < 0) {
            throw std::runtime_error("header unlock_write failed");
        }
    }

    void write_data(std::vector<uint8_t>& bytes) {
        ipcio_t writer = IPCIO_INIT;
        if (ipcio_connect(&writer, m_key) < 0) {
            throw std::runtime_error("data connect failed");
        }
        struct Disconnect {
            ipcio_t* buf;
            bool open = false;
            ~Disconnect() {
                if (open) {
                    ipcio_close(buf);
                }
                ipcio_disconnect(buf);
            }
        } disconnect{&writer, false};

        // 'W' raises start-of-data on the first buffer. 'w' leaves the
        // ring in the inactive-writer state, which never publishes a
        // partial buffer, so the reader blocks forever.
        if (ipcio_open(&writer, 'W') < 0) {
            throw std::runtime_error("data open failed");
        }
        disconnect.open = true;
        if (!bytes.empty()) {
            const auto wrote = ipcio_write(
                &writer, reinterpret_cast<char*>(bytes.data()), bytes.size());
            if (wrote != static_cast<ssize_t>(bytes.size())) {
                throw std::runtime_error("data write failed");
            }
        }
        if (ipcio_stop(&writer) < 0) {
            throw std::runtime_error("data stop failed");
        }
    }

private:
    RingPair(key_t key, ipcbuf_t header, ipcio_t data, uint64_t header_bufsz)
        : m_key(key),
          m_header(header),
          m_data(data),
          m_header_bufsz(header_bufsz) {}

    key_t m_key;
    ipcbuf_t m_header;
    ipcio_t m_data;
    uint64_t m_header_bufsz;
    bool m_live = true;
};

} // namespace

TEST_CASE("Pipeline reads one PSRDADA observation and writes a candidate",
          "[psrdada]") {
    constexpr SizeType kNChans     = 32;
    constexpr SizeType kNSamps     = 8192;
    constexpr SizeType kPulseStart = 4000;
    constexpr SizeType kPulseWidth = 4;
    constexpr uint8_t kBaseline    = 100;
    constexpr uint8_t kAmplitude   = 60;

    std::vector<uint8_t> bytes(kNChans * kNSamps, kBaseline);
    for (SizeType t = kPulseStart; t < kPulseStart + kPulseWidth; ++t) {
        for (SizeType c = 0; c < kNChans; ++c) {
            bytes[(t * kNChans) + c] =
                static_cast<uint8_t>(kBaseline + kAmplitude);
        }
    }

    auto ring = RingPair::create(bytes.size());
    ring.write_header([](char* header) {
        set_header(header, "NCHAN", "%d", 32);
        set_header(header, "NBIT", "%d", 8);
        set_header(header, "NPOL", "%d", 1);
        set_header(header, "NDIM", "%d", 1);
        set_header(header, "ORDER", "%s", "TF");
        set_header(header, "CFREQ", "%f", 1384.5);
        set_header(header, "BANDWIDTH", "%f", -32.0);
        set_header(header, "TSAMP", "%f", 1000.0);
        set_header(header, "UTC_START", "%s", "2020-01-02-03:04:05");
        set_header(header, "BEAM", "%d", 1);
    });
    ring.write_data(bytes);

    const auto out_dir = frost::test::unique_temp_dir("psrdada_e2e");

    frost::config::PipelineConfig cfg;
    cfg.rfi.broad.enabled        = false;
    cfg.rfi.narrow.enabled       = false;
    cfg.dedisp.dm_min            = 0.0F;
    cfg.dedisp.dm_max            = 50.0F;
    cfg.dedisp.dm_pulse_width    = 1000.0F;
    cfg.search.boxcar_max        = 32;
    cfg.search.detect_thresh     = 5.0F;
    cfg.search.cand_sep_time     = 5;
    cfg.search.cand_sep_filter   = 2;
    cfg.search.cand_sep_dm       = 1'000'000;
    cfg.search.cand_sep_dm_smear = 0.0F; // trial-count merge only
    cfg.nsamps_gulp              = kNSamps;
    cfg.baseline_length          = 1.0F;
    cfg.output.output_dir        = out_dir.string();
    cfg.async_io                 = false;

    {
        cfg.input.dada_key =
            fmt::format("{:x}", static_cast<std::uint32_t>(ring.key()));
        auto source = frost::pipeline::open_input(cfg.input);
        CHECK(source.fch1() == 1400.0);
        CHECK(source.foff() == -1.0);
        auto dedisperser = frost::pipeline::make_dmt_fdmt_plan(
            frost::pipeline::make_dedisp_plan_config(cfg, source));
        REQUIRE(kNSamps > dedisperser.get_dt_max() + cfg.search.boxcar_max);
        frost::pipeline::Pipeline pipeline(cfg, source);
        SizeType gulps = 0;
        while (pipeline.execute() != 0) {
            ++gulps;
        }
        CHECK(gulps == 1);
        CHECK(pipeline.profile().samples_read == kNSamps);
    }

    const auto best = frost::test::brightest_row(
        frost::test::read_cand(out_dir / "candidates.cand"));
    CHECK(best.snr > cfg.search.detect_thresh);
    CHECK(best.filter_idx == 2);
    CHECK(best.samp_idx >= kPulseStart);
    CHECK(best.samp_idx < kPulseStart + kPulseWidth + cfg.search.boxcar_max);
}

TEST_CASE("each PSRDADA beam of a multi-beam search matches its single-beam "
          "run",
          "[psrdada][multibeam]") {
    constexpr SizeType kNChans  = 32;
    constexpr SizeType kNSamps  = 12288;
    constexpr SizeType kNBeams  = 3;
    constexpr uint8_t kBaseline = 100;
    // A broadband pulse at a different time in each beam, on a ramp that
    // differs per beam, so a mix-up of beams shows in the output.
    auto beam_bytes = [&](SizeType beam) {
        std::vector<uint8_t> bytes(kNChans * kNSamps);
        std::mt19937 rng(77U + static_cast<unsigned>(beam));
        std::normal_distribution<float> noise(0.0F, 6.0F);
        for (auto& b : bytes) {
            b = static_cast<uint8_t>(
                std::clamp(std::round(kBaseline + noise(rng)), 0.0F, 255.0F));
        }
        const SizeType start = 5000 + (900 * beam);
        for (SizeType t = start; t < start + 4; ++t) {
            for (SizeType c = 0; c < kNChans; ++c) {
                bytes[(t * kNChans) + c] = static_cast<uint8_t>(
                    std::min<int>(bytes[(t * kNChans) + c] + 40, 255));
            }
        }
        return bytes;
    };
    auto fill = [](char* header) {
        set_header(header, "NCHAN", "%d", 32);
        set_header(header, "NBIT", "%d", 8);
        set_header(header, "NPOL", "%d", 1);
        set_header(header, "NDIM", "%d", 1);
        set_header(header, "ORDER", "%s", "TF");
        set_header(header, "CFREQ", "%f", 1384.5);
        set_header(header, "BANDWIDTH", "%f", -32.0);
        set_header(header, "TSAMP", "%f", 1000.0);
        set_header(header, "UTC_START", "%s", "2020-01-02-03:04:05");
        set_header(header, "BEAM", "%d", 1);
    };
    // Two rings per beam: one read by the multi-beam search, one by the
    // single-beam reference (a ring is read once).
    std::vector<RingPair> multi_rings;
    std::vector<RingPair> single_rings;
    for (SizeType k = 0; k < kNBeams; ++k) {
        auto bytes = beam_bytes(k);
        for (auto* rings : {&multi_rings, &single_rings}) {
            rings->push_back(RingPair::create(bytes.size()));
            rings->back().write_header(fill);
            auto copy = bytes;
            rings->back().write_data(copy);
        }
    }

    const auto dir = frost::test::unique_temp_dir("psrdada_multibeam");
    frost::config::PipelineConfig cfg;
    cfg.rfi.broad.enabled     = false;
    cfg.dedisp.dm_min         = 0.0F;
    cfg.dedisp.dm_max         = 50.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.search.boxcar_max     = 32;
    cfg.search.detect_thresh  = 6.0F;
    cfg.nsamps_gulp           = 4096;
    cfg.baseline_length       = 1.0F;
    cfg.memory_limit_mib      = 3072;
    cfg.output.output_dir     = (dir / "multi").string();

    std::vector<psrio::BlockSource> sources;
    sources.reserve(kNBeams);
    for (const auto& ring : multi_rings) {
        sources.emplace_back(
            RingReader(static_cast<std::uint32_t>(ring.key())));
    }
    std::vector<psrio::BlockSource*> ptrs;
    for (auto& source : sources) {
        ptrs.push_back(&source);
    }
    const auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, false);
    {
        frost::pipeline::MultiBeamPipeline pipeline(plan.configs, ptrs);
        while (pipeline.execute() != 0) {
        }
        for (SizeType k = 0; k < kNBeams; ++k) {
            CHECK(pipeline.beam(k).profile().samples_read == kNSamps);
        }
    }
    for (SizeType k = 0; k < kNBeams; ++k) {
        auto single_cfg = plan.configs[k];
        single_cfg.output.output_dir =
            (dir / ("single" + std::to_string(k))).string();
        {
            psrio::BlockSource source(
                RingReader(static_cast<std::uint32_t>(single_rings[k].key())));
            frost::pipeline::Pipeline pipeline(single_cfg, source);
            while (pipeline.execute() != 0) {
            }
        }
        auto read = [](const std::filesystem::path& path) {
            std::ifstream in(path);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        const auto single =
            read(std::filesystem::path(single_cfg.output.output_dir) /
                 "candidates.cand");
        const auto multi =
            read(std::filesystem::path(plan.configs[k].output.output_dir) /
                 "candidates.cand");
        INFO("beam " << (k + 1));
        CHECK_FALSE(single.empty());
        CHECK(multi == single);
    }
}
