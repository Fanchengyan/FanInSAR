# Resampling, multilooking, and downsampling

This page is the FanInSAR user's reference for choosing the correct kernel
when moving SAR data between grids. It distills the
`sar-resampling-kernels` agent skill into a developer-facing guide with
runnable examples based on the FanInSAR API.

If you only read one section, read [three-operations](#the-three-operations): the most common
SAR "resampling" bug is conflating *resampling* with *multilooking* and
*decimation*, which have fundamentally different mathematics.

:::{note}
This page reflects consensus across ISCE2, ISCE3/NISAR, ESA SNAP,
ESA Sentinel-1 IPF, GAMMA, and the canonical theoretical reference
[Hanssen & Bamler 1999](https://doi.org/10.1109/36.739168). Full source
citations are in the skill's `references/kernel_evidence.md`.
:::

:::{admonition} TL;DR
:class: tip

1. **Identify the operation first**: resampling, multilooking, or decimation?
2. **Resampling a complex SLC / wrapped ifg** → sinc/Lanczos (`a=4`). **Never** bilinear.
3. **Multilooking** → boxcar complex average. **Never** sinc. **Never** on phase alone.
4. **Downsampling** → low-pass anti-alias filter, then subsample.
5. **Intensity** → resample on `sqrt(intensity)`, then square.
:::

## The three operations

(three-operations)=

### 1. Resampling — interpolation to a new grid

**Goal**: move a signal from one grid to another at comparable resolution
(geocoding, coregistration, reprojection).

**Math**: bandlimited interpolation

$$
f_\text{out}(x) = \sum_k f_\text{in}[k] \cdot h(x - k)
$$

where $h$ is the reconstruction kernel (sinc, Lanczos, bilinear, B-spline).

**Kernel choice**: keyed on the data's physical type. See [](decision-table).

### 2. Multilooking — incoherent averaging for speckle reduction

**Goal**: reduce speckle noise by averaging $L \times L$ complex samples,
producing an equivalent number of looks $L^2$.

**Math**: boxcar (or Gaussian-weighted) complex average

$$
g[n] = \frac{1}{L^2} \sum_{(i,j) \in \text{block}_n} z[i, j]
$$

**Kernel choice**: **boxcar** (default) or **Gaussian** weighted average.
**Never** sinc/Lanczos as a multilook kernel — they have negative
side-lobes that decorrelate the averaged result.

:::{warning}
For a complex interferogram, **always average the complex samples**
$z = I \cdot e^{i\varphi}$ (or equivalently I/Q together), then take
$\arg(\cdot)$. Averaging the phase $\varphi$ alone produces a bell-shaped
histogram artifact. See [SNAP `MultilookOp` documentation](https://step.esa.int/main/wp-content/help/versions/13.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/MultilookOp.html).
:::

### 3. Downsampling (decimation) — coarser grid with anti-aliasing

**Goal**: produce a coarser-resolution version of a raster, typically for
storage, preview, or to match a coarse DEM grid.

**Math**: low-pass anti-alias filter, then integer-stride (or rational)
subsample

$$
g[n] = \sum_k f_\text{in}[nL + k] \cdot h_\text{lowpass}[k]
$$

**Kernel choice for the anti-alias filter**:

| Scenario | Filter |
|----------|--------|
| Complex SLC, also want speckle reduction | Boxcar complex average (this is just multilooking) |
| Complex SLC, preserve phase statistics | Taylor-windowed sinc ($a=4$) or raised-cosine sinc |
| Real smooth field (DEM, incidence) | Gaussian or B-spline order 4-5 |
| Integer label mask | **Mode** of $L \times L$ block, never mean |

:::{important}
Plain sinc interpolation to fractional coarser coordinates is **wrong**
for downsampling — it does not pre-filter, so out-of-band energy folds
back as aliasing. Always apply an explicit low-pass first.
:::

## Decision table

(decision-table)=

For the **resampling** operation (case 1 above), choose the kernel by
data type:

| Data type | Production kernel | Acceptable alt | Never use |
|-----------|-------------------|----------------|-----------|
| **SLC, wrapped ifg** (complex, full BW) | Lanczos $a=4$ | sinc (windowed), Lanczos $a=6$ | bilinear, nearest, bicubic(Keys) |
| **Geocoded SLC / GSLC** (NISAR, CSLC) | sinc (raised-cosine windowed) | Lanczos | bilinear |
| **Wrapped phase** (real radians) | $\exp(i\varphi)$ → Lanczos $a=4$ → `angle` | — | bilinear on $\varphi$ (errors up to $\pi$ at jumps) |
| **Coherence (already estimated, resampled)** | bilinear | B-spline 4, nearest | sinc (overkill) |
| **Coherence (re-estimation on new grid)** | re-estimate $\gamma$ on resampled SLC pair | — | resample the $\gamma$ estimate |
| **Amplitude** ($\sqrt{\text{intensity}}$) | Lanczos $a=4$ or B-spline 4 | bilinear | nearest |
| **Intensity / backscatter** | **resample on $\sqrt{\text{intensity}}$, then square** | — | direct bilinear on intensity |
| **Unwrapped phase** | bilinear | nearest | — |
| **DEM / height** | B-spline order 4-5 | bilinear, cubic | nearest |
| **Incidence / azimuth / heading angles** | bilinear | B-spline, nearest | — |
| **Hard label mask** (conncomp, layover, water) | nearest | — | bilinear, sinc |
| **Soft classification probabilities** | bilinear (renormalize after) | B-spline | nearest |
| **Already-multilooked complex** (low BW) | bilinear OK | Lanczos, B-spline | nearest |
| **Polarimetric C3/C4/T3/T4** | component-wise Lanczos + PD check | — | naive component-wise |

## FanInSAR's geocoding kernel table

FanInSAR fixes the geocoding kernel by the *physical kind* of the quantity —
never by array dtype — through
`faninsar.processing.geocoding.geo_resample.sample` and the on-demand entry
point `Stack.geocode(...)`. The mapping from mission-neutral asset kinds is
`faninsar.interferograms.products.ASSET_KIND_GEOCODE_KERNELS`:

| Geocode kind | Kernel | Asset kinds |
|--------------|--------|-------------|
| `complex` | Lanczos $a=4$ on the complex samples (phase-preserving) | complex interferogram |
| `phase` | $\exp(i\varphi)$ → Lanczos $a=4$ → `angle`, returned as float32 radians | wrapped phase |
| `continuous` | bilinear (`map_coordinates` order 1) | unwrapped phase, displacement, LOS, amplitude, coherence |
| `label` | nearest (`map_coordinates` order 0) | hard integer/boolean classes (explicit `kind` only) |

Notes on specific rows:

- **Wrapped phase** never interpolates $\varphi$ directly: bilinear on the
  angle produces errors up to $\pi$ wherever the field crosses the wrap.
  The `phase` kernel averages unit vectors instead, zeroing the magnitude of
  non-finite input samples and marking destinations invalid when the averaged
  vector magnitude is negligible.
- **Coherence** is *resampled*: FanInSAR bilinearly resamples the
  already-estimated $\gamma$ field during geocoding. Re-estimating
  $\gamma$ on a resampled SLC pair remains the higher-fidelity alternative
  of the decision table above.
- **Unwrapped phase** rides the `continuous` kernel. Bilinear interpolation
  is *locally unreliable across connected-component boundaries*, where the
  field jumps by $2\pi$ between components; geocoded products can show
  ringing along those seams. This is a documented limitation, not a
  different kernel.

## Geocoding Stack layers and derived arrays

The public indexed collection returns native `DataArray` objects.
Those arrays have no `.geocode()` method and are not `ProductLayer`
handles. Collection selection is `stack.interferograms.sel(pairs=...)`.

The geocode kernel table above is unchanged. The public `Stack.geocode`
input remains a typed radar product (`ProductLayer` or
`RadarDomainProduct`), not a native DataArray. That typed handle is an
advanced store/layer path, not the collection mainline.

```python
from faninsar.io.storage.scene_store import CoregisteredSceneStore

store = CoregisteredSceneStore.open("coreg/20240101")
slc_layer = store.layers.slc  # ProductLayer, not a DataArray
```

A store opened from a relative product path is unbound.
`ProductLayer.geocode()` then fails closed; pass the layer to
`stack.geocode(layer)` instead. Do not invent a DataArray geocode API.

Advanced typed-layer workflow (ProductLayer, not `stack.interferograms["wrapped_phase"]`
as a DataArray):

```python
# ifg is a typed product/layer view, not the indexed Dataset.
wrapped = ifg.wrapped_phase.geocode()
unwrapped = ifg.unwrapped_phase.geocode()
coherence = ifg.coherence.geocode()
components = ifg.connected_components.geocode()

# A handle obtained outside a Stack has no session; pass it explicitly.
wrapped = stack.geocode(ifg.wrapped_phase)
```

A Stack-bound ProductLayer already carries the product and its physical
type: `geocode()` takes only an optional `grid`, `path`, and `overwrite`.
An unbound handle fails closed with `InvalidProcessingStateError`.

Both phase layers contain real radians. Their types remain distinct:
`str(ifg.wrapped_phase.asset_kind)` is `"wrapped_phase"`, and
`str(ifg.unwrapped_phase.asset_kind)` is `"unwrapped_phase"`. The first selects
cyclic interpolation, the second continuous interpolation. Component labels use
`AssetKind.LABEL` and nearest-neighbor sampling. The kernel is always derived
from the declared `asset_kind`; there is no per-call `kind` override.
Typed `ifg.layers` lists accessible layer names. `wrapped_phase` and `amplitude`
are virtual: they derive from the committed complex interferogram, store no
payload, and report `path is None`. Accessing an unestimated optional result
(`coherence`, `unwrapped_phase`, `connected_components`) raises
`FileNotFoundError`.

On the Stack's standard grid, a committed layer saves to
`<source>/geocoded/<asset>/`. Different layers have independent children.
Matching results reuse the source and Reference write ids, grid, DEM context,
and kernel without loading the input raster. Source replacement invalidates
old handles; obtain a fresh handle from the Stack. A request on another grid
returns in memory unless `path=` is explicit.

For a derived array, supply its radar mapping once:

```python
from faninsar.interferograms.products import AssetKind
from faninsar.processing.geocoding import RadarDomainProduct

product = RadarDomainProduct(
    name="filtered_phase",
    values=filtered_phase,
    full_radar_shape=ifg.unwrapped_phase.full_radar_shape,
    multilook=ifg.unwrapped_phase.multilook,
    origin=ifg.unwrapped_phase.origin,
    asset_kind=AssetKind.UNWRAPPED_PHASE,
)
raster = stack.geocode(product)  # In-memory output.
raster = stack.geocode(product, path="results/filtered_phase")
```

A radar-domain `RadarDomainProduct` must declare `asset_kind`; only an
already georeferenced product (`crs` set) may omit it. Build a non-default
grid through the grid resolver rather than through `geocode`:

```python
coarser = stack.geocode(ifg.wrapped_phase, grid=stack.resolve_grid(resolution_m=60.0))
```

`path` names a complete product directory containing `item.json` and
`values.tif`; relative paths resolve from the current working directory. The
validity plane is the GeoTIFF's internal mask rather than a companion
`valid.tif`, so one file carries both the samples and their support. Geocoded
products written by an earlier release still read: their separate `valid`
asset is honoured when present.
No input-array content digest is computed. An in-memory product never reuses
an old output by pathname: an existing directory raises `FileExistsError`
unless `overwrite=True` requests recomputation and replacement. `stack.verify()`
checks product structure and declared array metadata, not payload checksums.
A deliberate rerun uses `overwrite=True` on the geocode call and publishes a
fresh write id. All computations return the geocoded raster even when it is
also saved.

Already georeferenced products pass through with a warning when no output or
resampling options are given. Explicit output or grid changes on those
products raise an error; use raster reprojection or export for those operations.

## Using FanInSAR's resamplers

For geocoding (radar → geographic), prefer the kind-driven engine over the
primitives below: `faninsar.processing.geocoding.sample(layer, coords,
kind=...)` and `Stack.geocode(...)` select the kernel from the table above
and handle validity, dtype checks, and chunking.

### Lanczos for complex SLC / ifg

`faninsar.processing.coregistration.resampling.lanczos_resample` is a phase-preserving
replacement for `scipy.ndimage.map_coordinates(order=1)` on complex SAR
data. It applies a separable Lanczos-$a$ kernel along rows then columns,
accumulating in float64 / complex128 to avoid precision bias:

```python
import numpy as np
from faninsar.processing.coregistration.resampling import lanczos_resample

# slc: 2D complex64 SLC burst, shape (az, rg)
# coords: output coordinates of shape (2, N), coords[0]=rows, coords[1]=cols
# as in scipy.ndimage.map_coordinates
resampled = lanczos_resample(slc, coords, a=4, mode="constant", cval=0.0)
```

For wrapped phase, convert to complex first, resample, then take `arg`:

```python
z = np.exp(1j * wrapped_phase)            # complex on the unit circle
z_resampled = lanczos_resample(z, coords, a=4)
phase_resampled = np.angle(z_resampled)   # wrap-invariant result
```

### Real-valued smooth fields

Use `scipy.ndimage.map_coordinates` directly:

```python
from scipy.ndimage import map_coordinates

# DEM, incidence angle, already-estimated coherence
dem_resampled = map_coordinates(dem, coords, order=1, mode="nearest")  # bilinear
dem_bspline = map_coordinates(dem, coords, order=4, mode="nearest")    # B-spline order 4
```

For label masks, use `order=0` (nearest).

### Raster-to-raster reprojection

`faninsar.processing.geometry.raster_ops.match_to_raster` wraps
`rasterio.warp.reproject` and currently defaults to
`Resampling.nearest`. **This default is conservative** — appropriate
for label masks but suboptimal for DEM, amplitude, and coherence. Pass
the algorithm explicitly:

```python
from rasterio.warp import Resampling
from faninsar.processing.geometry.raster_ops import match_to_raster

# For DEM or coherence:
dem_matched = match_to_raster(dem, src_profile, dst_profile,
                              algorithm=Resampling.bilinear)

# For complex ifg/SLC being moved to a new geographic grid:
# split into real/imag, resample each as bilinear (rasterio limitation),
# recombine. For phase fidelity, use lanczos_resample at explicit coords.
```

:::{todo}
`match_to_raster` should default to a dtype-aware kernel: complex →
lanczos (split real/imag), real → bilinear, integer → nearest. This is
tracked as a follow-up to the skill review.
:::

### Multilooking an interferogram

For a range x azimuth complex multilook:

```python
from scipy.ndimage.uniform_filter

def multilook_complex(z: np.ndarray, L: tuple[int, int]) -> np.ndarray:
    """Boxcar-average complex `z` by (L_rg, L_az). Phase-safe."""
    # uniform_filter computes the mean over the window — equivalent to
    # incoherent complex averaging when applied to complex input.
    real = uniform_filter(z.real.astype(np.float64), size=L, mode="reflect")
    imag = uniform_filter(z.imag.astype(np.float64), size=L, mode="reflect")
    return (real + 1j * imag).astype(z.dtype)

# Correct: average the complex ifg, then derive phase/intensity
z_ml = multilook_complex(ifg_complex, L=(8, 2))
phase_ml = np.angle(z_ml)
intensity_ml = np.abs(z_ml) ** 2

# WRONG — averaging phase directly produces bell-shaped histogram artifacts
# phase_ml_wrong = uniform_filter(np.angle(ifg_complex), size=(8, 2))
```

### Sub-pixel coregistration via FFT

When the operation is "apply a known integer + fractional shift `(dx, dy)`
to a complex image" — the canonical sub-pixel coregistration step — the
FFT-based shift is exact for bandlimited signals:

```python
def fft_shift(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    ny, nx = z.shape
    fx = np.fft.fftfreq(nx)
    fy = np.fft.fftfreq(ny)
    ramp = np.exp(-2j * np.pi * (fx[None, :] * dx + fy[:, None] * dy))
    return np.fft.ifft2(np.fft.fft2(z) * ramp).astype(z.dtype)
```

This is preferred over spatial-domain Lanczos when the shift is uniform
across the image. For spatially-varying shifts (e.g., from
`dense_offsets`), use `lanczos_resample` at per-pixel fractional
coordinates.

## Common mistakes

1. **"Bilinear is fine — it's faster."** → On complex SLC/ifg, bilinear
   produces a sub-pixel-offset-dependent phase bias that appears as burst
   seams and cm-level phantom deformation after unwrapping.

2. **"Multilooking is just bilinear decimation."** → Multilook is boxcar
   **complex** average. For ifg, average I/Q (or $z = I e^{i\varphi}$),
   then `arg`. Averaging phase alone is wrong.

3. **"Sinc is the right kernel for downsampling."** → Plain sinc to
   fractional coarser coordinates does not pre-filter; aliasing results.
   Use sinc low-pass → decimate, or multilook.

4. **"Resample the intensity field directly."** → Resample on
   `sqrt(intensity)` (amplitude), then square. Direct intensity
   interpolation biases undersampled data ([GAMMA TR](https://www.gamma-rs.ch/uploads/media/2017-2_TR_Interpolation_and_resampling.pdf)).

5. **"Resample the coherence estimate to a new grid."** → Re-estimate
   $\gamma$ over a window on the resampled SLC pair instead. Resampling
   the estimate loses spatial-support information.

6. **"Apply different kernels to different ifgs in a stack."** → Stack
   inconsistency. For time-series that will be differenced or inverted,
   all members must use the same kernel and weights, otherwise bias
   differences masquerade as deformation.

7. **"Use bicubic for higher quality on the SLC."** → Bicubic (Keys
   $\alpha=-0.5$) has non-flat group delay and produces phase bias on
   complex SAR. (Cubic is acceptable for real-valued smooth fields; not
   for complex.)

8. **"Nearest is safest."** → Aliases everything except hard integer-class
   labels.

## Advanced topics

### Mask-aware resampling

Sinc/Lanczos have negative side-lobes that pull energy from valid samples
into masked regions and vice versa. For rasters with NoData/NaN:

```python
def lanczos_resample_masked(data, mask, coords, a=4):
    masked_data = np.where(mask, data, 0)
    weight = np.where(mask, 1.0, 0.0)
    num = lanczos_resample(masked_data, coords, a=a)
    den = lanczos_resample(weight, coords, a=a)
    threshold = 0.5 * (2 * a) ** 2  # require ≥ 50% valid tap coverage
    return np.where(den > threshold,
                    num / np.where(den == 0, 1, den),
                    np.nan)
```

### Polarimetric matrices (C3/C4/T3/T4)

These matrices are Hermitian positive-definite. Naive component-wise
interpolation can break positive-definiteness:

1. Resample each element with Lanczos (off-diagonal complex) or B-spline
   (diagonal real).
2. Recompute $C = (C + C^\dagger) / 2$ to enforce Hermitian symmetry.
3. If any eigenvalue $\le 0$, clip to a small positive floor and
   reconstruct: `C = V @ diag(clipped_eigvals) @ V.conj().T`.

### M1 vs M2 path

Two equivalent paths from SLC pair to geocoded ifg:

- **M1**: geocode each SLC → form ifg on geo grid.
- **M2**: form ifg on radar grid → geocode the ifg.

M1 is the gold standard (Lanczos on each SLC), but ~2× the compute. M2
is preferred when the ifg has reduced bandwidth after conjugate
multiplication, making it more tolerant to kernel choice. **Pick one and
use it consistently across the stack** — mixing M1 and M2 within a stack
introduces path-inconsistent bias.

## References

- Hanssen, R. F., & Bamler, R. (1999). *Evaluation of interpolation kernels
  for SAR interferometry.* IEEE Transactions on Geoscience and Remote
  Sensing, 37(1), 318-321.
  [DOI: 10.1109/36.739168](https://doi.org/10.1109/36.739168) — canonical
  peer-reviewed evaluation of nearest, bilinear, 4-/6-point cubic, and
  truncated sinc kernels for SAR interferometry.

- GAMMA Remote Sensing (2017). *Interpolation and resampling — Technical
  Report.* [PDF](https://www.gamma-rs.ch/uploads/media/2017-2_TR_Interpolation_and_resampling.pdf) —
  recommends B-spline order 4-5 for MLI/DEM (partition-of-unity), Lanczos
  order 4+ for SLC, FFT-based resampling for sub-pixel coregistration,
  and interpolation on `sqrt(intensity)` rather than intensity.

- Slacikova, R., et al. (2011). *The effect of resampling methods on the
  interferogram phase quality and InSAR DEM accuracy.* EARSeL Symposium
  2011, Prague.
  [PDF](https://www.earsel.org/symposia/2011-symposium-Prague/Proceedings/PDF/Radar%20Remote%20Sensing/63%20ok25-a2521-slacikova.pdf) —
  empirical ERS-tandem comparison showing 6-point cubic convolution is
  statistically indistinguishable from truncated sinc for DEM generation
  at 40 m resolution.

- ESA SNAP Toolbox. *`MultilookOp` documentation.*
  [Link](https://step.esa.int/main/wp-content/help/versions/13.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/MultilookOp.html) —
  confirms multilook = "space-domain averaging of a single look image
  with a small sliding window" and warns against averaging phase alone.

- Kvasniy, S., et al. (2022). *Interpolation Methods with Phase Control
  for Backprojection of Complex-Valued SAR Data.* Sensors, 22(13), 4941.
  [DOI: 10.3390/s22134941](https://doi.org/10.3390/s22134941) — phase-control
  procedure extending linear/cubic/sinc interpolators for complex SAR
  backprojection, especially at THz frequencies.

- Internal skill: `~/.agents/skills/sar-resampling-kernels/SKILL.md` and
  `references/kernel_evidence.md` — full evidence chain with ISCE2 source
  citations and the failure-mode case study.
