# From a search to sorted candidates

This page takes one file from the search to a list of real bursts: search it
with cutouts, look at the plots, let FETCH score them if you have it, and sort
them in a browser. It assumes you have made a [first search](quickstart.md).

Use your own data. A few minutes on a bright pulsar are a good start, because
you know the DM to expect.

## Install the Python tools

`frost` does the search. Three small Python commands do the rest. In a clone of
the repository, with Python 3.10 or newer:

```bash
pip install ./python
```

They only read files, so they can also run on another computer than the search.

## 1. Search and keep cutouts

```bash
frost --file obs.fil --dm-max 1000 --provenance --output-dir out \
      --cutouts --cutout-snr-min 7 --cutout-dmt-span fetch
```

Add `--device cuda` on a GPU. `--cutouts` saves a small image of every
candidate, `--cutout-snr-min 7` leaves out the faintest, and
`--cutout-dmt-span fetch` makes the DM axis FETCH expects. `out/` then has

| File | |
|---|---|
| `candidates.cand` | the candidates, one per row |
| `candidates_cutouts_0000.h5` | their images, all in one file |
| `candidates_cutouts.manifest` | the list of image files; give this to the tools |
| `run.toml` | the settings of the run |

If you have the `.cand` file of an earlier search, cut its candidates out of
the data without searching again:

```bash
frost cutout --file obs.fil --cand out/candidates.cand \
             --provenance-file out/run.toml --output-dir cutouts \
             --cutout-snr-min 7 --cutout-dmt-span fetch
```

## 2. Look at them

```bash
frost-plot show out/candidates_cutouts.manifest --index 0 --save first.png
frost-plot batch out/candidates_cutouts.manifest --out-dir plots \
           --top 50 --html-gallery
```

The first draws one candidate. The second draws the 50 brightest and
`plots/gallery.html`, a page of thumbnails.

In a plot of a real burst

- the pulse is a straight vertical line in frequency and time;
- the DM-time plane is brightest at the candidate's DM and fades above and
  below it;
- the measured S/N against DM follows the dashed curve, that of a dispersed
  pulse.

Interference is often as bright at DM 0, or sits in a few channels only.

## 3. Score them with FETCH (optional)

[FETCH](https://github.com/devanshkv/fetch) is a set of neural networks that
tell bursts from interference. Install it as its own page describes, and add
frost's Python tools to the same environment:

```bash
pip install --no-deps ./python
frost-fetch predict out/candidates_cutouts.manifest --models a b c \
            --out-dir fetch
```

`fetch/fetch_summary.csv` has the probability from each model, and in `votes`
how many of them accept the candidate. In a container that you cannot install
into, run the tool from the clone instead:

```bash
PYTHONPATH=/path/to/frost/python/src \
    python -m frost_tools.fetch_adapter predict out/candidates_cutouts.manifest \
    --models a b c --out-dir fetch
```

## 4. Sort them in a browser

```bash
frost-view out/candidates_cutouts.manifest --fetch-csv fetch/fetch_summary.csv
```

Leave out `--fetch-csv` if you skipped FETCH. Open the address it prints. Press
`1` for real, `2` for RFI and `3` for ambiguous, and `?` for the other keys.
Every label is saved at once in `out/frost_labels.sqlite`. Stop with `Ctrl-C`
whenever you like; the next start goes on from there.

When the data are on a remote machine, either

- run `frost-view` there, and on your own computer the `ssh` command it
  prints, then open the same address; or
- copy the output directory to your computer and run `frost-view` on the copy.

## 5. Use the result

Plot what you labelled real:

```bash
frost-plot batch out/candidates_cutouts.manifest --out-dir real \
           --labels-db out/frost_labels.sqlite --labels real
```

The CSV link in `frost-view` saves the labels as a table. With that file, write
the real candidates to files of their own, for other programs:

```bash
frost-fetch unpack out/candidates_cutouts.manifest --out-dir real_h5 \
            --labels-csv frost_labels.csv
```

## If something looks wrong

| You see | Try |
|---|---|
| Too many candidates | `--cutout-snr-min 8`, `--cutout-members-min 3`, or more [RFI excision](../user_guide/rfi.md) |
| No image for a candidate | Pulses wider than 30 ms are left out: `--cutout-width-max 0` keeps them |
| A known burst is missing | A lower `--detect-thresh`, or [sub-bands](../user_guide/search.md#sub-band-search) for one that fills only part of the band |
| `frost-view` says the port is in use | `--port 8770`, or any other free one |

Please report problems as a
[GitHub issue](https://github.com/pravirkr/frost/issues), with the output of
`frost --version`, the command you ran, and `run.toml`.

## More

[Cutouts](../user_guide/cutouts.md) describes the files and every tool in full.
`--help` after any command lists its options.
