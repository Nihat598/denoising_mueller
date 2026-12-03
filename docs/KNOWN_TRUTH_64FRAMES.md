# Known-truth test with 64-frame acquisitions (3 December 2026)

The calf-brain and object tests compare every method with the mean of the second half of the frames. That reference is
itself a measurement, and for retardance it is biased: Lu-Chipman retardance is pushed away from 0° (and down from 180°)
by noise, and averaging only shrinks this bias as 1/N. To know which method gives the *correct* retardance, five
acquisitions of 64 frames each were taken on samples whose retardance is known in advance.

Reproduce everything with `python scripts/known_truth_64frames.py all` (about 35 minutes on 2 CPUs, almost all of it
BM3D). The figures and tables below are in `docs/figures/known_truth_64frames/`.

## Samples

Acquisitions 074, 075 and 076 are two stacked sheets of white paper, rotated by 0°, 45° and 90° between acquisitions:
a strongly depolarizing surface (depolarization about 0.9, like tissue) with almost no retardance. Acquisition 077 is a
quarter-wave plate in front of white paper; the light crosses the plate, scatters on the paper and crosses the plate
again, so the nominal retardance is 180° seen through a depolarization of 0.9. Acquisition 078 is the same plate with
a white strip of paper beside it, which gives a second zero-retardance region in the same image. All five were taken on
3 December with exposure 1 ms and gain 2, reconstructed with the 12 November calibration (copied to the folder
`2026-12-03_165618` named in the metadata). Frames were not shifted (no registration needed), the noise model is the
usual one (variance about 0.06 × I + 0.25), and saturation is at most 1 %.

The analysed regions are the whole paper field minus a 20-pixel border, the bright disc of the plate (paper seen
through the plate, eroded by 10 pixels) in 077 and 078, and the white strip of 078.

## The noise-free value

The nominal values (0° and 180°) are not reached even without noise, so the reference is estimated from the data. For
each region, the mean deviation from nominal of the 8-, 16-, 32- and 64-frame averages follows
mean_deviation² = d0² + c/N closely, and d0 is the noise-free value.

For the paper, d0 is 2.6 to 2.7°. A second, independent estimate agrees: the retardance vectors of frames 1–32 and
33–64 are correlated, and their product gives about 3° of noise-free retardance per pixel. About 1° of it is a real net
retardance of the two sheets, since its direction turns with the sheets (by roughly 50° and 90° for rotations of 45° and
90°); the rest is fine pixel-scale structure, partly from the paper and partly a fixed pattern of the instrument (about
1.5° of the vector field is shared between the rotated acquisitions).

For the plate, d0 is 4.1° (077) and 4.5° (078): the plate settles at about 175.5°, not 180°. Whether that comes from
the plate itself (design wavelength, order, tilt) or from the calibration cannot be told from these data; it does not
matter for the comparison, since every method is judged against the same value.

## Results

`knowntruth_bias.png` shows, for each method, the region-mean deviation from nominal and the noise-free band;
`knowntruth_maps.png` shows the maps behind it.

Frame averaging is always too high. On paper the 64-frame average still reads 4.8°, 2.1° above the noise-free value;
32 frames read 6.2°, 16 frames 8.3° and 8 frames 11.5°. On the plate (both acquisitions together) the 64-frame average is 1.6° too far from the noise-free value; in 078 it
reads 173.8° against a noise-free 175.5°.

Noise2Noise at the Mueller-matrix level, from one frame, reads 2.7° on paper, which is the noise-free value, and on
the plate is 0.2 to 0.65° off the noise-free value depending on the network (175.4° for the cavity_test network in 078). The three networks agree, and none of them had seen
these acquisitions. At the intensity level Noise2Noise is clearly worse (4.5° on paper, 6.8° from 180° on the plate),
about level with the 64-frame average, as on the brain.

Among the classical filters (calf-brain parameters), TV and NLM at the MM level are also close to the noise-free value
on paper (2.8° and 3.1°) and overshoot a little toward 180° on the plate. BM3D at the MM level goes the other way: 1.0°
on paper, below the noise-free 2.7°, so it smooths away real fine structure, and blotchy patches on the plate.

Depolarization does not separate the methods: every method agrees with the 64-frame value to within 0.01. The
azimuth of the plate is not uniform even in the 64-frame average, so it is not used; on the paper the azimuth is
almost undefined (retardance of a few degrees), and the smooth patches that Noise2Noise and BM3D produce there are
smoothed noise, not fibre orientation.

The usual score against frames 33–64 (`tables/standard_test_scores.csv`; the 64-frame average overlaps the reference,
so ignore its score) gives a weaker ranking. On paper, Noise2Noise has an nM error of 0.0113–0.0117 against 0.0124 for
the 32-frame average, but the intensity-level classical filters do slightly better (about 0.010) on a uniform surface.
On the plate scenes Noise2Noise (about 0.026) equals the 32-frame average (0.025); the noise-corrected score is at its
floor there because of the large dark areas and should not be quoted.

## What can be claimed

Noise2Noise applied to the Mueller matrix of a single frame gives retardance within about half a degree of the
noise-free value on two known samples, which is less biased than a 64-frame average (about one minute of acquisition at
1 s per frame), and it costs about one second per image on a CPU. It is not better than every classical filter on every
measure: TV and NLM at the MM level come close on these uniform samples. Uniform samples say nothing about edges or
tissue structure; the calf-brain results cover that side.

## Files

`docs/figures/known_truth_64frames/knowntruth_bias.png` is the summary dot plot; `knowntruth_maps.png` the deviation
maps (paper 074 and plate 078, jet, 0–20°); `maps_per_sample/maps_<acquisition>_<sample>.png` all four maps
(retardance, azimuth, depolarization, diattenuation) for the single frame, the 16-, 32- and 64-frame averages, N2N (MM)
and BM3D (MM), with the black mount and background shown grey; `tables/knowntruth_region_metrics.csv` every number per
region and method; `tables/standard_test_scores.csv` the usual scores.
