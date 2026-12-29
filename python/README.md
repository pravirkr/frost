# frost-tools

Python tools for the cutout files that [frost](https://github.com/pravirkr/frost)
writes:

- `frost-plot` draws a diagnostic plot of each candidate;
- `frost-view` sorts candidates into real, RFI and ambiguous in a browser;
- `frost-fetch` classifies whole cutout files with FETCH.

```bash
pip install ./python
```

They read files only and need numpy, h5py, matplotlib and scipy; frost itself
needs no Python. `docs/getting_started/sorting.md` is a tutorial, and the
Cutouts page of the user guide (`docs/user_guide/cutouts.md`) has the details.
