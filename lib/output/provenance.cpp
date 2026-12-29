#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <dmt/common/plans.hpp>
#include <fmt/format.h>
#include <psrio/baseband.hpp>
#include <toml++/toml.h>
#include <unistd.h>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/common/version.hpp>
#include <frost/output/provenance.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/pipeline/profile.hpp>

namespace frost::output {
namespace {
// TOML holds signed 64-bit integers.
int64_t toml_int(std::uint64_t n) { return static_cast<int64_t>(n); }

int64_t now_unix_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

toml::table intensity_input(const config::PipelineConfig& cfg,
                            const psrio::BlockSource& source) {
    return toml::table{
        {"nchans", toml_int(source.nchans())},
        {"sample_bits", bits_of(to_data_type(source.sample_type()))},
        {"tsamp_seconds", source.tsamp()},
        {"channel0_mhz", source.fch1()},
        {"channel_step_mhz", source.foff()},
        {"start_mjd", pipeline::start_mjd(source)},
        {"utc_start_unix", static_cast<int64_t>(source.utc_start())},
        {"refdm", source.refdm().value_or(0.0)},
        {"coherent_dm", pipeline::resolve_coherent_dm(cfg.dedisp, source)},
        {"channel_order", "stored order"},
        {
            "sample_reference",
            "absolute trailing-window endpoint; "
            "arrival at searched band bottom edge",
        },
    };
}

toml::table baseband_input(const config::PipelineConfig& cfg,
                           const psrio::BasebandSource& source,
                           const dmt::plans::CohFDMTPlan& plan) {
    toml::array groups;
    for (const auto n : plan.get_subband_groups()) {
        groups.push_back(toml_int(n));
    }
    return toml::table{
        {"mode", "baseband"},
        {"nsub", toml_int(plan.get_nsub())},
        {"subband_groups", std::move(groups)},
        {"sample_bits", source.nbit()},
        {"tbin_seconds", plan.get_tbin()},
        {"subband_mhz", static_cast<double>(plan.get_bw_sub())},
        {"f_min_mhz", static_cast<double>(plan.get_f_min())},
        {"f_max_mhz", static_cast<double>(plan.get_f_max())},
        {"sideband", config::to_string(cfg.baseband.sideband)},
        {"start_mjd", source.tstart()},
        {"utc_start_unix", static_cast<int64_t>(source.utc_start())},
        {"n_p", toml_int(plan.get_n_p())},
        {"nchans", toml_int(plan.get_nchans())},
        {"tsamp_seconds", plan.get_tsamp()},
        {"ndm_coh", toml_int(plan.get_ndm_coh())},
        {"ndm_fine", toml_int(plan.get_ndm_fine())},
        {"block_nsamps", toml_int(plan.get_block_nsamps())},
        {"stride_nsamps", toml_int(plan.get_stride_nsamps())},
        {"output_time_offset_seconds", plan.get_output_time_offset()},
        {
            "sample_reference",
            "absolute trailing-window endpoint in output samples; time is "
            "output_time_offset_seconds + sample * tsamp_seconds, arrival "
            "at the band bottom edge",
        },
    };
}
} // namespace

class RunProvenancePlan::Impl {
public:
    Impl(std::filesystem::path path,
         const config::PipelineConfig& cfg,
         toml::table input,
         std::span<const std::string> argv,
         const pipeline::MemoryCheck* memory)
        : m_path(std::move(path)) {
        m_record.insert("schema_version", 1);
        m_record.insert("started_unix_ns", now_unix_ns());
        if (memory != nullptr) {
            const auto& e = memory->estimate;
            m_record.insert(
                "memory_plan",
                toml::table{
                    {"pool", memory->device_memory ? "device" : "host"},
                    {"available_or_limited_bytes",
                     toml_int(memory->available_bytes)},
                    {"estimated_bytes", toml_int(e.total_bytes)},
                    {"input_bytes", toml_int(e.input_bytes)},
                    {"rfi_bytes", toml_int(e.rfi_bytes)},
                    {"fdmt_bytes", toml_int(e.fdmt_bytes)},
                    {"postprocess_bytes", toml_int(e.postprocess_bytes)},
                    {"reserve_bytes", toml_int(e.reserve_bytes)},
                });
            if (memory->device_memory) {
                const auto& h = memory->host_estimate;
                m_record["memory_plan"].as_table()->insert(
                    "host",
                    toml::table{
                        {"available_bytes",
                         toml_int(memory->host_available_bytes)},
                        {"estimated_bytes", toml_int(h.total_bytes)},
                        {"input_bytes", toml_int(h.input_bytes)},
                        {"rfi_bytes", toml_int(h.rfi_bytes)},
                        {"plan_and_candidates_bytes", toml_int(h.fdmt_bytes)},
                        {"postprocess_bytes", toml_int(h.postprocess_bytes)},
                    });
            }
        }
        m_record.insert("config_effective", toml::parse(cfg.to_toml_string()));
        m_cutouts = cfg.cutout.enabled;
        toml::array command;
        for (const auto& arg : argv) {
            command.push_back(arg);
        }
        m_record.insert("argv", std::move(command));
        const auto& info = build_info();
        m_record.insert("build", toml::table{
                                     {"frost_version", info.version},
                                     {"frost_revision", info.revision},
                                     {"dmt_revision", info.dmt_revision},
                                     {"psrio_revision", info.psrio_revision},
                                     {"compiler", info.compiler},
                                     {"build_type", info.build_type},
                                     {"gpu_toolchain", info.gpu_toolchain},
                                     {"native_arch", info.native_arch},
                                     {"cpu_arch", info.cpu_arch},
                                 });
        m_record.insert("input", std::move(input));
    }
    void execute(std::string_view status,
                 const pipeline::RunProfile& p,
                 std::string_view error) {
        m_record.insert_or_assign("status", status);
        m_record.insert_or_assign("updated_unix_ns", now_unix_ns());
        m_record.insert_or_assign("error", error);
        if (status == "failed") {
            m_record.erase("run");
            m_record.erase("memory");
        } else {
            m_record.insert_or_assign(
                "run", toml::table{
                           {"threads", p.threads},
                           {"gulps", toml_int(p.gulps)},
                           {"samples_read", toml_int(p.samples_read)},
                           {"samples_searched", toml_int(p.samples_searched)},
                           {"dropped_global", toml_int(p.dropped_global)},
                           {"dropped_per_dm", toml_int(p.dropped_per_dm)},
                           {"candidates", toml_int(p.candidates)},
                           {"wall_seconds", p.wall_s},
                       });
            if (m_cutouts) {
                insert_cutouts(*m_record["run"].as_table(), p);
            }
            m_record.insert_or_assign(
                "memory",
                toml::table{
                    {"input_reserved_bytes", toml_int(p.input_reserved_bytes)},
                    {"host_rfi_reserved_bytes", toml_int(p.rfi_reserved_bytes)},
                    {"device_rfi_reserved_bytes",
                     toml_int(p.device_rfi_reserved_bytes)},
                    {"device_upload_reserved_bytes",
                     toml_int(p.device_upload_reserved_bytes)},
                    {"engine_reported_bytes",
                     toml_int(p.engine_reported_bytes)},
                    {"postprocess_reserved_bytes",
                     toml_int(p.postprocess_reserved_bytes)},
                    {"peak_pending_candidates",
                     toml_int(p.peak_pending_candidates)},
                });
        }
        if (!m_path.parent_path().empty()) {
            std::filesystem::create_directories(m_path.parent_path());
        }
        auto tmp = m_path;
        tmp += fmt::format(".tmp.{}", static_cast<long>(::getpid()));
        try {
            std::ofstream out(tmp);
            out << m_record << '\n';
            out.close();
            if (!out) {
                throw std::runtime_error(fmt::format(
                    "Cannot write run provenance: {}", m_path.string()));
            }
            std::filesystem::rename(tmp, m_path);
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw;
        }
    }

private:
    static void insert_cutouts(toml::table& run,
                               const pipeline::RunProfile& p) {
        const auto& c = p.cutouts;
        run.insert("cutout_written", toml_int(c.written));
        run.insert("cutout_files", toml_int(c.files));
        run.insert("cutout_skipped_filter", toml_int(c.skipped_filter));
        run.insert("cutout_skipped_limit", toml_int(c.skipped_limit));
        run.insert("cutout_dropped_evicted", toml_int(c.dropped_evicted));
        run.insert("cutout_dropped_queue", toml_int(c.dropped_queue));
        run.insert("cutout_ring_bytes", toml_int(c.ring_bytes));
        run.insert("cutout_device_bytes", toml_int(c.device_bytes));
        run.insert("cutout_seconds", p.cutout_s);
        run.insert("cutout_stage1_seconds", c.stage1_s);
        run.insert("cutout_stage2_seconds", c.stage2_s);
        run.insert("cutout_norm_seconds", c.norm_s);
        run.insert("cutout_write_seconds", c.write_s);
    }

    std::filesystem::path m_path;
    toml::table m_record;
    bool m_cutouts = false;
};
RunProvenancePlan::RunProvenancePlan(std::filesystem::path path,
                                     const config::PipelineConfig& cfg,
                                     const psrio::BlockSource& source,
                                     std::span<const std::string> argv,
                                     const pipeline::MemoryCheck* memory)
    : m_impl(std::make_unique<Impl>(
          std::move(path), cfg, intensity_input(cfg, source), argv, memory)) {}
RunProvenancePlan::RunProvenancePlan(std::filesystem::path path,
                                     const config::PipelineConfig& cfg,
                                     const psrio::BasebandSource& source,
                                     const dmt::plans::CohFDMTPlan& plan,
                                     std::span<const std::string> argv)
    : m_impl(std::make_unique<Impl>(std::move(path),
                                    cfg,
                                    baseband_input(cfg, source, plan),
                                    argv,
                                    nullptr)) {}
RunProvenancePlan::~RunProvenancePlan()                            = default;
RunProvenancePlan::RunProvenancePlan(RunProvenancePlan&&) noexcept = default;
RunProvenancePlan&
RunProvenancePlan::operator=(RunProvenancePlan&&) noexcept = default;
void RunProvenancePlan::execute(std::string_view status,
                                const pipeline::RunProfile& profile,
                                std::string_view error) {
    m_impl->execute(status, profile, error);
}
} // namespace frost::output
