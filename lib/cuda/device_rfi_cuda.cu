// Device RFI core and flags: construction, validation, the per-block
// clean() dispatcher, the host-only flag combination phase (docs/rfi.md
// "Dead channels", "Broad-band excision"), and the public
// DeviceRfi/WaterfallBuffer wrappers. Bandpass/scan measurement lives in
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
#if defined(FROST_ENABLE_CUDA)
    if (backend != dmt::Backend::kCUDA) {
        throw std::invalid_argument(
            "DeviceRfi was built for CUDA and was given another backend");
    }
#elif defined(FROST_ENABLE_HIP)
    if (backend != dmt::Backend::kHIP) {
        throw std::invalid_argument(
            "DeviceRfi was built for HIP and was given another backend");
    }
#else
    throw std::invalid_argument("DeviceRfi requires a CUDA or HIP build");
#endif
    if (device_id < 0) {
        throw std::invalid_argument("device_id must be >= 0");
    }
    prepare::rfi::detail::validate_cleaner(m_cfg, layout, baseline_length);
    FROST_CUDA_CHECK(cudaSetDevice(device_id));
    const double window_samples =
        static_cast<double>(baseline_length) / layout.tsamp;
    m_window_len = std::max(static_cast<SizeType>(window_samples),
                            static_cast<SizeType>(kMinWindow));
    m_smooth_radius =
        std::max<SizeType>(static_cast<SizeType>(window_samples / 2), 1);
    m_time_radius = std::max<SizeType>(m_smooth_radius / 4, 1);
    m_chan_radius = std::max<SizeType>(layout.nchans / 60, 1);
    m_narrow      = m_cfg.narrow.enabled &&
                    (is_floating(layout.dtype) || bits_of(layout.dtype) > 4);
    m_clip        = m_cfg.narrow.threshold;
    m_rezero      = m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kSubtract ||
                    m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot;
    m_transform   = m_rezero || m_cfg.equalize;
    if (m_codes) {
        m_chunk = codes_chunk(m_cfg, baseline_length, layout.tsamp);
        // The chunk halo must cover the time-fill radius exactly.
        if (m_chunk.halo != m_time_radius) {
            throw std::logic_error("DeviceRfi: codes chunk halo mismatch");
        }
    }
    // Equalised output level and noise, from the input's sample depth, as
    // RFICleaner sets them.
    if (!is_floating(layout.dtype)) {
        const int nbits = bits_of(layout.dtype);
        m_eq_loc        = static_cast<float>(uint64_t{1} << (nbits - 1));
        m_eq_scale      = static_cast<float>(uint64_t{1} << nbits) / 16.0F;
    }
    m_row_bytes =
        layout.nchans * static_cast<SizeType>(bits_of(layout.dtype)) / 8;
    build_static_mask();
}

RfiDeviceOutput DeviceRfi::Impl::execute(std::span<const uint8_t> host,
                                         SizeType stride,
                                         SizeType nsamps,
                                         SizeType block,
                                         dmt::Stream stream) {
    if (stride != m_row_bytes) {
        throw std::invalid_argument("device RFI requires a tightly packed row "
                                    "(stride == nchans * bits / 8)");
    }
    if (nsamps > m_layout.max_nsamps) {
        throw std::invalid_argument(
            "device RFI block exceeds the layout's max_nsamps");
    }
    if (block < nsamps || block == 0) {
        throw std::invalid_argument(
            "device RFI block must cover the real samples");
    }
    if (host.size() < nsamps * stride) {
        throw std::invalid_argument("device RFI input span is short");
    }
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto q      = queue_of(stream);
    const int i_ns    = as_int(nsamps, "nsamps");
    const int i_block = as_int(block, "block");
    const int i_nch   = as_int(m_layout.nchans, "nchans");
    const int i_row   = as_int(m_row_bytes, "row bytes");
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
    const auto bytes =
        static_cast<std::size_t>(block) * static_cast<std::size_t>(m_row_bytes);
    fit(m_bytes, bytes);
    return {reinterpret_cast<float*>(raw(m_bytes)),
            block * m_layout.nchans,
            {gpu_backend(), m_device_id}};
}

RfiDeviceOutput DeviceRfi::Impl::execute_device(SizeType nsamps,
                                                SizeType block,
                                                dmt::Stream stream) {
    if (m_layout.dtype != DataType::kFloat32) {
        throw std::logic_error(
            "DeviceRfi::execute_device requires a float32 BlockLayout");
    }
    if (nsamps > m_layout.max_nsamps) {
        throw std::invalid_argument(
            "device RFI block exceeds the layout's max_nsamps");
    }
    if (block < nsamps || block == 0) {
        throw std::invalid_argument(
            "device RFI block must cover the real samples");
    }
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto q      = queue_of(stream);
    const int i_ns    = as_int(nsamps, "nsamps");
    const int i_block = as_int(block, "block");
    const int i_nch   = as_int(m_layout.nchans, "nchans");
    const int i_row   = as_int(m_row_bytes, "row bytes");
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
    dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
        validate_samples<D>(q, i_ns, i_nch, i_row);
    });
    m_block      = static_cast<SizeType>(i_block);
    m_nsamps     = static_cast<SizeType>(i_ns);
    m_have_block = true;

    prepare::rfi::RfiReport report;
    report.nsamps       = m_nsamps;
    report.chans_zapped = count_zeros(m_static);
    report.chans_masked = report.chans_zapped;
    if (i_ns < std::max(kMinWindow, kMinBlockSamps)) {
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
    m_calibration_windows = std::max<SizeType>(m_nsamps / m_window_len, 1);
    ++m_block_index;
    return {m_mask_host, report};
}

SizeType DeviceRfi::Impl::memory_usage() const noexcept {
    return m_bytes.capacity() * sizeof(uint8_t) +
           m_normalized.capacity() * sizeof(float) +
           m_codes_out.capacity() * sizeof(uint8_t) +
           m_scratch.capacity() * sizeof(float) +
           m_samples.capacity() * sizeof(float) +
           m_work.capacity() * sizeof(float) +
           m_work2.capacity() * sizeof(float) +
           m_loc.capacity() * sizeof(float) +
           m_scale.capacity() * sizeof(float) +
           m_inv.capacity() * sizeof(float) +
           m_unmeasured.capacity() * sizeof(int) +
           m_sdet.capacity() * sizeof(float) +
           m_cmin.capacity() * sizeof(float) +
           m_cmax.capacity() * sizeof(float) +
           m_mask.capacity() * sizeof(uint8_t) +
           m_time_flags.capacity() * sizeof(uint8_t) +
           m_counters.capacity() * sizeof(int) +
           m_flagged.capacity() * sizeof(int) +
           m_moments.capacity() * sizeof(prepare::rfi::detail::MomentSums) +
           m_poly_basis.capacity() * sizeof(float) +
           m_poly_coef.capacity() * sizeof(double) +
           m_skeep.capacity() * sizeof(double) +
           m_rowstd.capacity() * sizeof(float) +
           (m_kspec_pos.capacity() + m_kspec_neg.capacity()) *
               sizeof(prepare::rfi::detail::Span) +
           m_kspec_whole.capacity() * sizeof(uint8_t) +
           m_good_prefix.capacity() * sizeof(int) +
           m_zdot_sums.capacity() * sizeof(prepare::rfi::detail::ZdotSums) +
           (m_kchan_pos.capacity() + m_kchan_neg.capacity()) *
               sizeof(prepare::rfi::kernels::KadaneState) +
           (m_zdot_a.capacity() + m_zdot_b.capacity()) * sizeof(float) +
           (m_seg_pos.capacity() + m_seg_neg.capacity()) *
               sizeof(prepare::rfi::detail::Segment) +
           (m_clip_mean.capacity() + m_clip_inv.capacity() +
            m_out_loc.capacity() + m_out_scale.capacity()) *
               sizeof(float) +
           m_first_bad.capacity() * sizeof(unsigned long long);
}

SizeType DeviceRfi::Impl::host_memory_usage() const noexcept {
    const auto sum = [](const auto&... v) {
        return ((v.capacity() * sizeof(*v.data())) + ...);
    };
    return sum(m_static, m_mask_host, m_flagged_host, m_sdet_host, m_cmin_host,
               m_cmax_host, m_unmeasured_host, m_moments_host, m_scale_host,
               m_rowstd_host, m_kspec_whole_host, m_zdot_sums_host,
               m_kchan_pos_host, m_kchan_neg_host, m_clip_mean_host,
               m_clip_inv_host);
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
    if (m_transform) {
        // Here, not when the waterfall is asked for: a following short block
        // is calibrated with it either way.
        measure_output(q, nchans, block, nsamps, m_layout.df < 0.0);
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
}

void DeviceRfi::Impl::build_static_mask() {
    m_static.assign(m_layout.nchans, 1);
    prepare::rfi::apply_manual_killmask(m_static, m_cfg.zap_chans);
    for (SizeType c = 0; c < m_layout.nchans; ++c) {
        const double f = m_layout.f0 + (static_cast<double>(c) * m_layout.df);
        for (const auto& r : m_cfg.zap_freqs) {
            if (f >= r.lo && f <= r.hi) {
                m_static[c] = 0;
            }
        }
    }
    m_mask_host = m_static;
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
        report.samps_broad = broadband_time_flags(
            m_sdet_host, m_smooth_radius, m_cfg.broad.threshold,
            m_cfg.broad.boxcar_max, time_flags);
    }
    if (static_good > 0 && m_cfg.dropout.enabled) {
        report.samps_dropout = prepare::rfi::detail::dropout_time_flags(
            m_rowstd_host, m_cfg.dropout.min_std_fraction, time_flags);
    }
    if (static_good > 0 && m_cfg.kadane_spectrum.enabled) {
        for (std::size_t s = 0; s < time_flags.size(); ++s) {
            if (m_kspec_whole_host[s] != 0 && time_flags[s] == 0) {
                time_flags[s] = 1;
                ++report.samps_kadane;
            }
        }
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
    if (backend != gpu_backend())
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

class WaterfallBuffer::Impl {
public:
    Impl(dmt::Backend backend, int device_id) : device{backend, device_id} {
        if (backend != gpu_backend())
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
WaterfallBuffer::WaterfallBuffer(dmt::Backend backend, int device_id)
    : m_impl(std::make_unique<Impl>(backend, device_id)) {}
WaterfallBuffer::~WaterfallBuffer()                          = default;
WaterfallBuffer::WaterfallBuffer(WaterfallBuffer&&) noexcept = default;
WaterfallBuffer&
WaterfallBuffer::operator=(WaterfallBuffer&&) noexcept = default;
dmt::Stream WaterfallBuffer::stream() const { return {m_impl->queue}; }

} // namespace frost::pipeline::device
