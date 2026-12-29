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
needs no Python. The Cutouts page of the frost user guide
(`docs/user_guide/cutouts.md`) describes them.
