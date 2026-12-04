# Frozen baseline

Percent values except ID switches. Pooled over all chunks (CDC Document 04 scoring).

## comp-extra

Commit `c93ebe4`, baseline v1.

| detector | SD at conf 0.5 |
|---|---|
| rfdetr | 0.2386 |
| yolox | 0.1317 |

| detector / tracker | IDF1 | HOTA | MOTA | IDSW |
|---|---|---|---|---|
| rfdetr / iou | 51.66 | 42.02 | 23.14 | 9 |
| rfdetr / boxmot_bytetrack | 50.33 | 43.07 | 20.10 | 2 |
| rfdetr / boxmot_ocsort | 49.35 | 40.91 | 23.42 | 4 |
| rfdetr / boxmot_botsort | 49.23 | 42.39 | 22.45 | 3 |
| yolox / iou | 29.82 | 29.56 | -14.25 | 17 |
| yolox / boxmot_bytetrack | 29.85 | 30.68 | -12.31 | 9 |
| yolox / boxmot_ocsort | 28.56 | 28.83 | -9.77 | 9 |
| yolox / boxmot_botsort | 28.84 | 29.67 | -7.19 | 6 |

Detection checksums: rfdetr `d0a2b2ec1f11`, yolox `cbee052fb412`

## comp-validate

Commit `c93ebe4`, baseline v1.

| detector | SD at conf 0.5 |
|---|---|
| rfdetr | 0.2761 |
| yolox | 0.0967 |

| detector / tracker | IDF1 | HOTA | MOTA | IDSW |
|---|---|---|---|---|
| rfdetr / iou | 60.74 | 44.52 | 34.26 | 2 |
| rfdetr / boxmot_bytetrack | 61.47 | 45.05 | 32.13 | 1 |
| rfdetr / boxmot_ocsort | 62.92 | 44.39 | 40.64 | 1 |
| rfdetr / boxmot_botsort | 62.13 | 45.67 | 37.45 | 1 |
| yolox / iou | 28.65 | 25.74 | -8.30 | 2 |
| yolox / boxmot_bytetrack | 27.70 | 26.48 | -15.53 | 2 |
| yolox / boxmot_ocsort | 25.83 | 23.80 | -4.47 | 1 |
| yolox / boxmot_botsort | 24.08 | 24.23 | -10.00 | 0 |

Detection checksums: rfdetr `686363a4a1e4`, yolox `79e22acba9b7`

## ft23-validate

Commit `c93ebe4`, baseline v1.

| detector | SD at conf 0.5 |
|---|---|
| rfdetr | 0.4843 |
| yolox | 0.4695 |

| detector / tracker | IDF1 | HOTA | MOTA | IDSW |
|---|---|---|---|---|
| rfdetr / iou | 55.13 | 48.60 | 17.87 | 358 |
| rfdetr / boxmot_bytetrack | 53.01 | 46.79 | 1.82 | 207 |
| rfdetr / boxmot_ocsort | 56.95 | 49.54 | 23.33 | 267 |
| rfdetr / boxmot_botsort | 58.87 | 51.11 | 25.35 | 111 |
| yolox / iou | 55.69 | 48.84 | 24.04 | 374 |
| yolox / boxmot_bytetrack | 55.71 | 48.30 | 19.47 | 249 |
| yolox / boxmot_ocsort | 56.30 | 49.04 | 27.32 | 292 |
| yolox / boxmot_botsort | 58.74 | 50.94 | 29.21 | 162 |

Halves by recording (tune: 18 recordings, 249 chunks, 81568 boxes; holdout: 17 recordings, 160 chunks, 51201 boxes).

| detector / tracker | tune IDF1 | holdout IDF1 |
|---|---|---|
| rfdetr / iou | 56.22 | 53.30 |
| rfdetr / boxmot_bytetrack | 53.91 | 51.51 |
| rfdetr / boxmot_ocsort | 57.80 | 55.49 |
| rfdetr / boxmot_botsort | 60.04 | 56.93 |
| yolox / iou | 57.70 | 52.14 |
| yolox / boxmot_bytetrack | 57.09 | 53.26 |
| yolox / boxmot_ocsort | 58.28 | 52.82 |
| yolox / boxmot_botsort | 60.58 | 55.52 |

Detection checksums: rfdetr `97bb891fb1f8`, yolox `17b4d79d6a5a`
