# Data

`nbaiot_small.npz` is a 59,000-row per-device sample of the **N-BaIoT** dataset:

> Y. Meidan, M. Bohadana, Y. Mathov, Y. Mirsky, A. Shabtai, D. Breitenbacher, Y. Elovici, "N-BaIoT:
> Network-based Detection of IoT Botnet Attacks Using Deep Autoencoders," IEEE Pervasive Computing,
> 17(3), 2018. Dataset: UCI Machine Learning Repository #442, https://doi.org/10.24432/C5RC8J

The original dataset is licensed under **CC BY 4.0**; this derived sample is redistributed under the same
licence (it is not covered by the MIT licence of the code).

Contents: `X` (59,000 x 115 Kitsune damped-window statistics, float16), `y` (class index), `d` (device
index), `pos` (relative position of the row in its capture file, used for the temporal split), `devices`,
`classes`. Nine devices; up to 3,000 benign rows and 400 rows per attack subtype per device, sampled
uniformly over each capture file. The 40 variance/covariance statistics overflowed float16 and are dropped
by `data.py`, leaving 75 features.

To use another copy, set `NBAIOT_SMALL=/path/to/file.npz`.
