# Configuration files

Every setting can be kept in a TOML file and loaded with `--config`:

```bash
frost --config survey.toml --file obs.fil
```

Options on the command line override the file, so one file can hold a
survey's settings while each run names its input:

```bash
frost --config survey.toml --file obs.fil --detect-thresh 7
```

An input given on the command line replaces any input the file sets:
`--file` clears a `dada_key` from the file, and `--dada-key` clears
`files`.

## Example

```toml
nsamps_gulp = 131072

[device]
device = "cuda"

[dedisp]
dm_min          = 100.0
dm_max          = 3000.0
dm_max_snr_loss = 0.05

[search]
boxcar_max     = 512
subband_levels = 2
detect_thresh  = 7.0

[rfi]
zero_dm   = "zdot"
zap_freqs = [[1525.0, 1559.0]]

[rfi.moments]
enabled = true

[rfi.iqrm]
enabled = true
```

## Rules

- A file may set any subset of keys; the rest keep their defaults.
- Parsing is strict. An unknown key, a value of the wrong type or a negative
  count is an error, so a misspelt key fails instead of being ignored.
- Values are checked together after the command line is applied: for
  example `dm_max_snr_loss` must be in `(0, 1)` and `boxcar_max` below
  `nsamps_gulp`.
- `[baseband]` is for `frost baseband` only: plain `frost` stops with an error
  if the file changes a default there. `frost baseband` in turn refuses the
  settings of the intensity search it does not use.
- `--provenance` records the effective settings of a run in the
  `[config_effective]` table of `run.toml`, with the same keys (see
  [Memory and performance](resources.md#provenance)). To reuse them, copy
  that table's contents into a configuration file without the
  `config_effective.` prefix on the table names.

## Every key and its default

```toml
# Top level
nsamps_gulp      = 262144   # samples per gulp
verbosity        = 0        # 0 warnings, 1 as -v, 2 as -vv
async_io         = true     # read the next gulp while searching this one

[input]
files        = []           # input files in time order (.fil, .sf/.fits or one .h5)
dada_key     = ""           # PSRDADA key (hex); exclusive with files
beam         = 0            # 0-based beam of a multi-beam HDF5 file

[device]                    # for the RFI excision and the search
device           = "cpu"    # cpu | cuda | hip
device_id        = 0        # GPU ordinal
nthreads         = 1        # OpenMP threads on CPU
memory_limit_mib = 0        # MiB for the selected backend; 0 = automatic

[dedisp]
dm_min         = 0.0        # pc cm^-3
dm_max         = 1000.0     # pc cm^-3
dm_pulse_width = 40.0       # expected intrinsic width, microseconds
dm_max_snr_loss = 0.1       # (0, 1): dmt's S/N-loss trial spacing
coherent_dm    = 0.0        # coherent dedispersion DM, or "auto" from the input
subband_max_snr_loss = 0.0  # (0, 1): prune sub-band trials; 0 searches all

[search]
boxcar_max             = 4096          # widest matched filter, samples (<= 4096; 128 in frost baseband)
wtsp                   = 2.0           # width spacing: 2 doubles, 1 every width
use_trapezoid          = false         # trapezoids for widths >= 3
detect_thresh          = 6.0           # S/N threshold
peak_mode              = "per_width"   # per_width | across_widths | all
max_candidates         = 131072        # detections per engine call
max_cands_per_dm       = 16            # detections per plane and DM trial (<= 1024)
max_pending_candidates = 0             # carried across gulps; 0 = max_candidates, at most 1048576
cluster_mode           = "chain"       # chain | seeded | off (write every detection)
cand_sep_time          = 3             # clustering tolerance in time, samples
cand_sep_filter        = 6             # clustering tolerance in width index
cand_sep_dm            = 200           # clustering tolerance in DM trials
cand_sep_dm_smear      = 8.0           # physical DM tolerance; 0 = trials only
subband_levels         = 0             # 0 full band; each level halves again
waterfall_nbits        = 32            # 32 float, or 8: codes 128 + 8 z (small GPUs)

[output]
output_dir     = "."
beam           = 0          # 1-based beam in file names; 0 = from the input
per_gulp_files = false      # one <utc>_<beam>.cand per gulp
provenance     = false      # write run.toml
cand_format    = "standard" # standard (23 cols) | extended (# header + 27 cols)

[cutout]                    # --cutouts and `frost cutout`
enabled       = false       # cut candidates out during the search
output_dir    = ""          # empty: output.output_dir
layout        = "consolidated"  # consolidated | per-candidate
dtype         = "fp32"      # fp32 | fp16
dmt_span      = "zoomed"    # zoomed | fetch (0 to twice the DM)
subband_mode  = "best-full" # best-full | best | full: bands cut out
dmt_exact     = false       # every channel at every DM (slow; fetch only)
ntime         = 256         # plane shapes, 16 to 1024
nfreq         = 256
ndm           = 256
shard_size    = 24576       # candidates per file, a multiple of 32
snr_min       = 0.0         # lowest S/N cut out
dm_min        = 0.0         # DM range cut out; dm_max = 0 is no limit
dm_max        = 0.0
width_max     = 30.0        # widest pulse cut out, ms; 0 is no limit
members_min   = 0           # smallest cluster cut out; 0 is no limit
max_per_gulp  = 0           # brightest per gulp; 0 is all
ring_mib      = 0           # recent data per beam, MiB; 0 is automatic

[baseband]                  # read only by `frost baseband`
# sideband   = "lower"      # required there: upper | lower
# freq_range = [660.0, 942.0]  # MHz; absent keeps every subband
tsamp      = 0.0            # required there: time resolution, microseconds

[rfi]
baseline_length = 2.0       # seconds; RFI and calibration window
zap_chans = []              # inclusive channel ranges, e.g. [[0, 10], [250, 255]]
zap_freqs = []              # inclusive MHz ranges, e.g. [[1420.0, 1421.0]]
fill      = "neighbour"     # neighbour | mean | noise
zero_dm   = "off"           # off | subtract | zdot | poly
zero_dm_degree = 8          # degree in frequency of zero_dm = "poly"
mask_grow = 0               # widen moments/IQRM masks by N channels
seed      = 24301           # seed for random replacement

[rfi.narrow]
enabled   = true
threshold = 5.0

[rfi.broad]
enabled    = true
threshold  = 5.0
boxcar_max = 1

[rfi.dropout]
enabled          = false
min_std_fraction = 0.1

[rfi.moments]
enabled      = false        # true in frost baseband unless set here
threshold    = 4.0
kurtosis_max = 0.0          # 0 = off

[rfi.iqrm]
enabled   = false           # true in frost baseband unless set here
threshold = 3.0

[rfi.kadane_channel]
enabled      = false
threshold    = 7.0
min_duration = 0.05         # seconds

[rfi.kadane_spectrum]
enabled             = false
threshold           = 7.0
min_bandwidth       = 10.0  # MHz
whole_band_fraction = 0.8
```

The [CLI reference](../reference/cli.md) maps each option to its key; the
other keys can be set only in a file. The RFI keys are explained in
[RFI excision](rfi.md).
