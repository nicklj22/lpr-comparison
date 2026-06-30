# Phase 2 audit report

_Generated: 2026-05-07T23:33:24_

Source: teammate-prepared splits at `dataset/dataset/{train,val,test}/`

## Manifest summary

Total rows: **8207**

By split: test=1236, train=5742, val=1229

By source: ds25=2002, ds26=2371, ds27=2422, ds28=330, ds29=1082

## Label format audit (Concern #1)

Sampled 50 labels per split.

| split | files | sampled | empty | boxes | issues | status |
|---|---:|---:|---:|---:|---:|:---:|
| train | 5742 | 50 | 0 | 52 | 0 | OK |
| val | 1229 | 50 | 0 | 57 | 0 | OK |
| test | 1236 | 50 | 0 | 62 | 0 | OK |

## Split verification (Concern #1, line 53)

| split | images | labels | parity | unique sizes | sources |
|---|---:|---:|:---:|---:|---|
| train | 5742 | 5742 | OK | 542 | ds27=1695, ds26=1659, ds25=1401, ds29=757, ds28=230 |
| val | 1229 | 1229 | OK | 153 | ds27=363, ds26=355, ds25=300, ds29=162, ds28=49 |
| test | 1236 | 1236 | OK | 149 | ds27=364, ds26=357, ds25=301, ds29=163, ds28=51 |

## Plate color labels (Concern #3)

Total classified: **8207**

### Overall distribution
| color | count | pct |
|---|---:|---:|
| black | 4645 | 56.6% |
| other | 1935 | 23.6% |
| white | 1383 | 16.9% |
| red | 150 | 1.8% |
| yellow | 88 | 1.1% |
| green | 6 | 0.1% |

### By split
| split | black | green | other | red | white | yellow |
|---|---:|---:|---:|---:|---:|---:|
| train | 3220 | 4 | 1387 | 106 | 964 | 61 |
| val | 690 | 2 | 288 | 23 | 215 | 11 |
| test | 735 | 0 | 260 | 21 | 204 | 16 |

### By source
| source | black | green | other | red | white | yellow |
|---|---:|---:|---:|---:|---:|---:|
| ds25 | 904 | 6 | 681 | 68 | 321 | 22 |
| ds26 | 1588 | 0 | 476 | 82 | 224 | 1 |
| ds27 | 2013 | 0 | 337 | 0 | 72 | 0 |
| ds28 | 59 | 0 | 78 | 0 | 129 | 64 |
| ds29 | 81 | 0 | 363 | 0 | 637 | 1 |

## pHash leakage check (Concern #1, lines 49-50)

Threshold: Hamming distance ≤ **5**

| metric | value |
|---|---|
| hashed (train) | 5742 |
| hashed (val) | 1229 |
| hashed (test) | 1236 |
| leak pairs | 0 |
| test images with leak | 0 |
| leak rate (test images) | 0.00% |

> Leak rate within acceptable bound (≤ 0.5%).

