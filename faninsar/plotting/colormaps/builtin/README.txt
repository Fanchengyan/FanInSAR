FanInSAR phase color lookup tables

Each file contains 256 RGB samples in [0, 1]. For index i, the phase is
-180 + i * 360 / 256 degrees. The normal-vision CIELAB L* maxima occur at
index 127 (-1.40625 degrees), aligned with the SCM romaO lightness maximum.

coronaO and coronaDeepO derive from MintPy cmy; nacreO and nacreDeepO derive
from MintPy dismph. The Deep variants use a custom lightness profile shaped
with reference to romaO and have darker minima and wider L* ranges. These are
independently named derived designs, not official Scientific Colour Maps.
The O suffix denotes a cyclic palette and does not imply SCM affiliation.
All four traverse from cyan/blue at -90 degrees to red/orange at +90 degrees.
The nacre tables use cyclic reflection around index 127 to align that direction
while retaining their original lightness peak and opposite sample at index 255.

The opal family uses the same phase alignment. opalO and opalLCO derive from
coronaO and nacreO respectively, with adjusted lightness and gamut-aware chroma;
opalO also uses a smoothed chroma envelope. LC means low chroma. D denotes a
deeper lightness profile. opalDO and opalLCDO retain the respective coronaDeepO and
nacreDeepO lightness and hue profiles while adjusting chroma smoothly to reduce
variation in adjacent chromatic CIEDE2000 steps. A small Lab-space gamut
retraction is applied where needed; these tables are not RGB-clipped.

MintPy: https://github.com/insarlab/MintPy
License: https://github.com/insarlab/MintPy/blob/main/LICENSE
GPL-3.0-or-later; Copyright 2016 Zhang Yunjun and Heresh Fattahi;
Copyright 2013 Heresh Fattahi.

Scientific Colour Maps 8.0.1 by Fabio Crameri (MIT License):
https://doi.org/10.5281/zenodo.8409685
