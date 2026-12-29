#include <string_view>

#include <fmt/core.h>

#include <frost/pipeline/profile.hpp>

namespace frost::pipeline {

std::string format_run_profile(const RunProfile& profile) {
    const double output_s = profile.dedup_s + profile.write_s;
    const double staged   = profile.read_s + profile.rfi_s + profile.dedisp_s +
                            profile.cluster_s + output_s + profile.cutout_s;
    std::string out =
        fmt::format("{:<14}{:>10}{:>8}\n", "Stage", "Time (s)", "%");
    const auto stage = [&](std::string_view name, double seconds) {
        out += fmt::format("{:<14}{:>10.2f}{:>8.1f}\n", name, seconds,
                           staged > 0.0 ? 100.0 * seconds / staged : 0.0);
    };
    stage("read", profile.read_s);
    stage("rfi", profile.rfi_s);
    stage("search", profile.dedisp_s);
    stage("cluster", profile.cluster_s);
    stage("output", output_s);
    if (profile.cutout_s > 0.0) {
        stage("cutouts", profile.cutout_s);
    }
    out += fmt::format("{:<14}{:>10.2f}\n", "total wall", profile.wall_s);

    if (profile.planes.size() > 1) {
        out += fmt::format("\n{:<14}{:>15}{:>12}\n", "Plane", "Band (MHz)",
                           "Detections");
        for (const auto& p : profile.planes) {
            out += fmt::format(
                "{:<14}{:>15}{:>12}\n",
                fmt::format("{}.{}{}", p.subband_level, p.subband_idx,
                            p.staggered ? " staggered" : ""),
                fmt::format("{:.6g}-{:.6g}", p.f_low_mhz, p.f_high_mhz),
                p.detected);
        }
    }
    return out;
}

} // namespace frost::pipeline
