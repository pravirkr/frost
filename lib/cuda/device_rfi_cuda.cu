// Device RFI core and flags: construction, validation, the per-block
// clean() dispatcher, the host-only flag combination phase (docs/rfi.md
// "Dead channels", "Broad-band excision"), and the public
// DeviceRfi/DeviceQueue wrappers. Bandpass/scan measurement lives in
// the sibling device_rfi_measure_cuda.cu; the apply phase (docs/rfi.md
// "Replacement"), normalization and codes in device_rfi_apply_cuda.cu.
// See lib/cuda/device_rfi_detail.cuh for why they stay split that way.

#include "lib/cuda/device_rfi_detail.cuh"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline::device {

DeviceRfi::Impl::Impl(dmt::Backend backend,
                      int device_id,
                      prepare::rfi::RfiConfig cfg,
                      const prepare::rfi::BlockLayout& layout,
                      float baseline_length,
                      bool waterfall_codes)
    : m_device_id(device_id),
      m_cfg(std::move(cfg)),
      m_layout(layout),
      m_codes(waterfall_codes) {
    if (backend != gpu::kBackend) {
        throw std::invalid_argument(
            "DeviceRfi was given a backend this build does not have");
    }
    if (device_id < 0) {
        throw std::invalid_argument("device_id must be >= 0");
    }
    prepare::rfi::detail::validate_cleaner(m_cfg, layout, baseline_length);
    FROST_CUDA_CHECK(cudaSetDevice(device_id));
    m_geom = prepare::rfi::detail::plan_cleaner(m_cfg, layout, baseline_length);
    m_clip = m_cfg.narrow.threshold;
    if (m_codes) {
        m_chunk = codes_chunk(m_cfg, baseline_length, layout.tsamp);
    }
    m_static    = prepare::rfi::detail::static_mask(m_cfg, layout);
    m_mask_host = m_static;
}

void DeviceRfi::Impl::check_block(SizeType nsamps, SizeType block) const {
    if (nsamps > m_layout.max_nsamps) {
        throw std::invalid_argument(
            "device RFI block exceeds the layout's max_nsamps");
    }
    if (block < nsamps || block == 0) {
        throw std::invalid_argument(
            "device RFI block must cover the real samples");
    }
}

RfiDeviceOutput DeviceRfi::Impl::execute(std::span<const uint8_t> host,
                                         SizeType stride,
                                         SizeType nsamps,
                                         SizeType block,
                                         dmt::Stream stream) {
    if (stride != m_geom.row_bytes) {
        throw std::invalid_argument("device RFI requires a tightly packed row "
                                    "(stride == nchans * bits / 8)");
    }
    check_block(nsamps, block);
    if (host.size() < nsamps * stride) {
        throw std::invalid_argument("device RFI input span is short");
    }
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto q      = queue_of(stream);
    const int i_ns    = as_int(nsamps, "nsamps");
    const int i_block = as_int(block, "block");
    const int i_nch   = as_int(m_layout.nchans, "nchans");
    const int i_row   = as_int(m_geom.row_bytes, "row bytes");
    const auto bytes =
        static_cast<std::size_t>(i_block) * static_cast<std::size_t>(i_row);
    fit(m_bytes, bytes);
    FROST_CUDA_CHECK(cudaMemsetAsync(raw(m_bytes), 0, bytes, q));
    if (i_ns > 0 && !host.empty()) {
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_bytes), host.data(),
                                         static_cast<std::size_t>(i_ns) *
                                             static_cast<std::size_t>(i_row),
                                         cudaMemcpyHostToDevice, q));
    }
    return execute_loaded(q, i_ns, i_block, i_nch, i_row);
}

dmt::DeviceSpan<float> DeviceRfi::Impl::input_float_buffer(SizeType block) {
    if (m_layout.dtype != DataType::kFloat32) {
        throw std::logic_error(
            "DeviceRfi::input_float_buffer requires a float32 BlockLayout");
    }
    if (block == 0 || block > m_layout.max_nsamps) {
        throw std::invalid_argument(
            "DeviceRfi::input_float_buffer block out of range");
    }
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto bytes = static_cast<std::size_t>(block) *
                       static_cast<std::size_t>(m_geom.row_bytes);
    fit(m_bytes, bytes);
    return {reinterpret_cast<float*>(raw(m_bytes)),
            block * m_layout.nchans,
            {gpu::kBackend, m_device_id}};
}

RfiDeviceOutput DeviceRfi::Impl::execute_device(SizeType nsamps,
                                                SizeType block,
                                                dmt::Stream stream) {
    if (m_layout.dtype != DataType::kFloat32) {
        throw std::logic_error(
            "DeviceRfi::execute_device requires a float32 BlockLayout");
    }
    check_block(nsamps, block);
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto q      = queue_of(stream);
    const int i_ns    = as_int(nsamps, "nsamps");
    const int i_block = as_int(block, "block");
    const int i_nch   = as_int(m_layout.nchans, "nchans");
    const int i_row   = as_int(m_geom.row_bytes, "row bytes");
    const auto bytes =
        static_cast<std::size_t>(i_block) * static_cast<std::size_t>(i_row);
    if (m_bytes.size() < bytes) {
        throw std::logic_error(
            "DeviceRfi::execute_device called before input_float_buffer()");
    }
    if (i_ns < i_block) {
        const auto used =
            static_cast<std::size_t>(i_ns) * static_cast<std::size_t>(i_row);
        FROST_CUDA_CHECK(
            cudaMemsetAsync(raw(m_bytes) + used, 0, bytes - used, q));
    }
    return execute_loaded(q, i_ns, i_block, i_nch, i_row);
}

RfiDeviceOutput DeviceRfi::Impl::execute_loaded(
    cudaStream_t q, int i_ns, int i_block, int i_nch, int i_row) {
    // No block is held until this one has been validated.
    m_have_block    = false;
    m_cleaned       = false;
    m_apply_pending = false;
    dispatch_dtype(m_layout.dtype,
                   [&]<DataType D>() { validate_samples<D>(q, i_ns, i_nch); });
    m_block      = static_cast<SizeType>(i_block);
    m_nsamps     = static_cast<SizeType>(i_ns);
    m_have_block = true;

    prepare::rfi::RfiReport report;
    report.nsamps       = m_nsamps;
    report.chans_zapped = count_zeros(m_static);
    report.chans_masked = report.chans_zapped;
    if (m_nsamps < kMinBlockSamps) {
        m_sdet_host.assign(m_nsamps, 0.0F);
        if (m_calibration_windows == 0) {
            m_mask_host = m_static;
        } else {
            report.chans_masked       = count_zeros(m_mask_host);
            report.calibration_reused = true;
        }
        ++m_block_index;
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
        upload_mask(q);
        return {m_mask_host, report};
    }
    m_calibration_windows = 0;
    m_mask_host           = m_static;
    dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
        clean<D>(q, i_ns, i_block, i_nch, i_row, report);
    });
    m_calibration_windows = std::max<SizeType>(m_nsamps / m_geom.window_len, 1);
    ++m_block_index;
    return {m_mask_host, report};
}

namespace {
template <typename... Vectors>
SizeType capacity_bytes(const Vectors&... vectors) noexcept {
    return ((vectors.capacity() * sizeof(typename Vectors::value_type)) + ...);
}
} // namespace

SizeType DeviceRfi::Impl::memory_usage() const noexcept {
    return capacity_bytes(
        m_bytes, m_normalized, m_codes_out, m_scratch, m_samples, m_work,
        m_work2, m_loc, m_scale, m_inv, m_unmeasured, m_sdet, m_cmin, m_cmax,
        m_mask, m_time_flags, m_counters, m_flagged, m_moments, m_poly_basis,
        m_poly_coef, m_skeep, m_rowstd, m_kspec_pos, m_kspec_neg, m_kspec_whole,
        m_good_prefix, m_zdot_sums, m_kchan_pos, m_kchan_neg, m_zdot_a,
        m_zdot_b, m_seg_pos, m_seg_neg, m_clip_mean, m_clip_inv, m_out_loc,
        m_out_scale, m_first_bad);
}

SizeType DeviceRfi::Impl::host_memory_usage() const noexcept {
    return capacity_bytes(
        m_static, m_mask_host, m_flagged_host, m_sdet_host, m_cmin_host,
        m_cmax_host, m_unmeasured_host, m_moments_host, m_scale_host,
        m_rowstd_host, m_kspec_whole_host, m_zdot_sums_host, m_kchan_pos_host,
        m_kchan_neg_host, m_clip_mean_host, m_clip_inv_host);
}

void DeviceRfi::Impl::upload_mask(cudaStream_t q) {
    fit(m_mask, m_mask_host.size());
    if (m_mask_host.empty()) {
        return;
    }
    FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_mask), m_mask_host.data(),
                                     m_mask_host.size(), cudaMemcpyHostToDevice,
                                     q));
}

template <DataType D>
void DeviceRfi::Impl::clean(cudaStream_t q,
                            int nsamps,
                            int block,
                            int nchans,
                            int row,
                            prepare::rfi::RfiReport& report) {
    measure_bandpass<D>(q, nsamps, nchans, row, report);
    if (m_cfg.moments.enabled || m_cfg.iqrm.enabled ||
        m_cfg.kadane_channel.enabled) {
        channel_stats<D>(q, nsamps, nchans, row, report);
    }
    const SizeType static_good = scan<D>(q, nsamps, nchans, row, report);

    std::vector<uint8_t> time_flags;
    build_flags(q, nsamps, nchans, static_good, time_flags, report);

    apply<D>(q, nsamps, block, nchans, row, time_flags, report);
    if (m_geom.transform) {
        // Here, not when the waterfall is asked for: a following short block
        // is calibrated with it either way.
        measure_output(q, nchans, block, nsamps, m_layout.df < 0.0);
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
}

void DeviceRfi::Impl::build_flags(cudaStream_t q,
                                  int nsamps,
                                  int nchans,
                                  SizeType static_good,
                                  std::vector<uint8_t>& time_flags,
                                  prepare::rfi::RfiReport& report) {
    const auto t   = Clock::now();
    const int nwin = window_count(nsamps);
    if (static_good > 0) {
        for (int c = 0; c < nchans; ++c) {
            if (m_mask_host[static_cast<std::size_t>(c)] != 0 &&
                m_unmeasured_host[static_cast<std::size_t>(c)] ==
                    prepare::rfi::detail::kTooNoisy) {
                m_mask_host[static_cast<std::size_t>(c)] = 0;
                ++report.chans_dead;
                continue;
            }
            if (m_mask_host[static_cast<std::size_t>(c)] == 0 ||
                m_unmeasured_host[static_cast<std::size_t>(c)] < nwin) {
                continue;
            }
            if (!(m_cmax_host[static_cast<std::size_t>(c)] >
                  m_cmin_host[static_cast<std::size_t>(c)])) {
                m_mask_host[static_cast<std::size_t>(c)] = 0;
                ++report.chans_dead;
            }
        }
    }
    report.chans_masked = count_zeros(m_mask_host);
    time_flags.assign(static_cast<std::size_t>(nsamps), 0);
    if (static_good > 0 && m_cfg.broad.enabled) {
        report.samps_broad = prepare::rfi::detail::broadband_time_flags(
            m_sdet_host, m_geom.smooth_radius, m_cfg.broad.threshold,
            m_cfg.broad.boxcar_max, time_flags);
    }
    if (static_good > 0 && m_cfg.dropout.enabled) {
        report.samps_dropout = prepare::rfi::detail::dropout_time_flags(
            m_rowstd_host, m_cfg.dropout.min_std_fraction, time_flags);
    }
    if (static_good > 0 && m_cfg.kadane_spectrum.enabled) {
        report.samps_kadane = prepare::rfi::detail::whole_band_time_flags(
            m_kspec_whole_host, time_flags);
    }
    const auto n = static_cast<SizeType>(nchans);
    const auto nchunks =
        prepare::rfi::detail::chunk_count(static_cast<SizeType>(nsamps));
    if (m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot) {
        // Zero until a block fits them (resize value-initialises); with no
        // unmasked channel the previous fit is kept, as on the host.
        fit(m_zdot_a, n);
        fit(m_zdot_b, n);
    }
    if (static_good > 0 && m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot) {
        std::vector<float> a(n), b(n);
        prepare::rfi::detail::fit_zdot(m_zdot_sums_host, nchunks, n, a, b);
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_zdot_a), a.data(),
                                         n * sizeof(float),
                                         cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_zdot_b), b.data(),
                                         n * sizeof(float),
                                         cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
    if (m_cfg.kadane_channel.enabled) {
        std::vector<prepare::rfi::detail::Segment> pos(n), neg(n);
        if (static_good > 0) {
            prepare::rfi::detail::kadane_channel_segments(
                m_cfg.kadane_channel, m_layout.tsamp, nchunks, n,
                m_kchan_pos_host, m_kchan_neg_host, m_mask_host, pos, neg);
        }
        fit(m_seg_pos, n);
        fit(m_seg_neg, n);
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_seg_pos), pos.data(),
                                         n * sizeof(pos[0]),
                                         cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_seg_neg), neg.data(),
                                         n * sizeof(neg[0]),
                                         cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
    report.samps_flagged = static_cast<SizeType>(std::count(
        time_flags.begin(), time_flags.end(), static_cast<uint8_t>(1)));
    report.t_flags       = seconds_since(t);
}

SizeType DeviceRfi::memory_usage() const noexcept {
    return m_impl->memory_usage();
}

SizeType DeviceRfi::host_memory_usage() const noexcept {
    return m_impl->host_memory_usage();
}

DeviceRfi::DeviceRfi(dmt::Backend backend,
                     int device_id,
                     prepare::rfi::RfiConfig cfg,
                     const prepare::rfi::BlockLayout& layout,
                     float baseline_length,
                     bool waterfall_codes)
    : m_impl(std::make_unique<Impl>(backend,
                                    device_id,
                                    std::move(cfg),
                                    layout,
                                    baseline_length,
                                    waterfall_codes)) {}

DeviceRfi::~DeviceRfi()                               = default;
DeviceRfi::DeviceRfi(DeviceRfi&&) noexcept            = default;
DeviceRfi& DeviceRfi::operator=(DeviceRfi&&) noexcept = default;

RfiDeviceOutput DeviceRfi::execute(std::span<const uint8_t> host,
                                   SizeType stride,
                                   SizeType nsamps,
                                   SizeType block,
                                   dmt::Stream stream) {
    return m_impl->execute(host, stride, nsamps, block, stream);
}

void DeviceRfi::skip_blocks(uint64_t count) noexcept {
    m_impl->skip_blocks(count);
}

std::span<const float> DeviceRfi::zero_dm_series() const {
    return m_impl->zero_dm_series();
}

dmt::DeviceSpan<float> DeviceRfi::input_float_buffer(SizeType block) {
    return m_impl->input_float_buffer(block);
}

RfiDeviceOutput
DeviceRfi::execute_device(SizeType nsamps, SizeType block, dmt::Stream stream) {
    return m_impl->execute_device(nsamps, block, stream);
}

dmt::DeviceSpan<const float> DeviceRfi::normalize_to_fdmt(SizeType nchans,
                                                          SizeType nsamps,
                                                          SizeType valid_nsamps,
                                                          bool flip_chans,
                                                          dmt::Stream stream) {
    return m_impl->normalize_to_fdmt(nchans, nsamps, valid_nsamps, flip_chans,
                                     stream);
}

dmt::DeviceSpan<const uint8_t>
DeviceRfi::codes_to_fdmt(SizeType nchans,
                         SizeType nsamps,
                         SizeType valid_nsamps,
                         bool flip_chans,
                         dmt::Stream stream,
                         prepare::rfi::RfiReport& report) {
    return m_impl->codes_to_fdmt(nchans, nsamps, valid_nsamps, flip_chans,
                                 stream, report);
}

SizeType available_memory(dmt::Backend backend, int device_id) {
    if (backend != gpu::kBackend)
        throw std::invalid_argument("unavailable GPU backend");
    int previous = 0;
    FROST_CUDA_CHECK(cudaGetDevice(&previous));
    FROST_CUDA_CHECK(cudaSetDevice(device_id));
    std::size_t free = 0, total = 0;
    const auto status = cudaMemGetInfo(&free, &total);
    FROST_CUDA_CHECK(cudaSetDevice(previous));
    FROST_CUDA_CHECK(status);
    return free;
}

class DeviceQueue::Impl {
public:
    Impl(dmt::Backend backend, int device_id) : device{backend, device_id} {
        if (backend != gpu::kBackend)
            throw std::invalid_argument("unavailable GPU backend");
        FROST_CUDA_CHECK(cudaSetDevice(device_id));
        FROST_CUDA_CHECK(
            cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    }
    ~Impl() {
        cudaSetDevice(device.id);
        cudaStreamSynchronize(queue);
        cudaStreamDestroy(queue);
    }
    dmt::Device device;
    cudaStream_t queue{};
};
DeviceQueue::DeviceQueue(dmt::Backend backend, int device_id)
    : m_impl(std::make_unique<Impl>(backend, device_id)) {}
DeviceQueue::~DeviceQueue()                                 = default;
DeviceQueue::DeviceQueue(DeviceQueue&&) noexcept            = default;
DeviceQueue& DeviceQueue::operator=(DeviceQueue&&) noexcept = default;
dmt::Stream DeviceQueue::stream() const { return {m_impl->queue}; }

} // namespace frost::pipeline::device
