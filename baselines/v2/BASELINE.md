# Frozen baseline

Percent values except ID switches. Pooled over all chunks (CDC Document 04 scoring).

## ft23-validate

Commit `2e686e1`, baseline v2.
`oracle` rows are the same trackers on ground-truth boxes.

| detector | SD at conf 0.5 |
|---|---|
| rfdetr | 0.4843 |
| rfdetr_l_base | 0.5216 |
| rfdetr_l_comp | 0.5110 |
| yolo26x_seed0_heldout | 0.1117 |
| yolox | 0.4695 |

| detector / tracker | IDF1 | HOTA | MOTA | IDSW |
|---|---|---|---|---|
| rfdetr / iou | 55.13 | 48.60 | 17.87 | 358 |
| rfdetr / boxmot_bytetrack | 53.01 | 46.79 | 1.82 | 207 |
| rfdetr / boxmot_ocsort | 56.95 | 49.54 | 23.33 | 267 |
| rfdetr / boxmot_botsort | 58.87 | 51.11 | 25.35 | 111 |
| rfdetr_l_base / iou | 59.80 | 51.54 | 25.47 | 360 |
| rfdetr_l_base / boxmot_bytetrack | 56.83 | 49.20 | 9.53 | 185 |
| rfdetr_l_base / boxmot_ocsort | 61.25 | 52.33 | 31.08 | 259 |
| rfdetr_l_base / boxmot_botsort | 62.61 | 53.67 | 32.09 | 152 |
| rfdetr_l_comp / iou | 58.72 | 50.77 | 19.84 | 278 |
| rfdetr_l_comp / boxmot_bytetrack | 54.80 | 47.89 | -0.84 | 155 |
| rfdetr_l_comp / boxmot_ocsort | 60.72 | 51.90 | 26.95 | 203 |
| rfdetr_l_comp / boxmot_botsort | 61.64 | 52.94 | 27.46 | 137 |
| yolo26x_seed0_heldout / iou | 20.13 | 20.86 | -41.90 | 427 |
| yolo26x_seed0_heldout / boxmot_bytetrack | 20.23 | 21.30 | -54.10 | 238 |
| yolo26x_seed0_heldout / boxmot_ocsort | 20.77 | 20.93 | -28.63 | 255 |
| yolo26x_seed0_heldout / boxmot_botsort | 22.54 | 22.65 | -35.31 | 154 |
| yolox / iou | 55.69 | 48.84 | 24.04 | 374 |
| yolox / boxmot_bytetrack | 55.71 | 48.30 | 19.47 | 249 |
| yolox / boxmot_ocsort | 56.30 | 49.04 | 27.32 | 292 |
| yolox / boxmot_botsort | 58.74 | 50.94 | 29.21 | 162 |
| oracle / iou | 99.91 | 99.93 | 99.98 | 21 |
| oracle / boxmot_bytetrack | 99.90 | 93.79 | 99.80 | 0 |
| oracle / boxmot_ocsort | 99.92 | 99.93 | 99.97 | 7 |
| oracle / boxmot_botsort | 99.95 | 99.67 | 99.98 | 4 |

Halves by recording (tune: 18 recordings, 249 chunks, 81568 boxes; holdout: 17 recordings, 160 chunks, 51201 boxes).

| detector / tracker | tune IDF1 | holdout IDF1 |
|---|---|---|
| rfdetr / iou | 56.22 | 53.30 |
| rfdetr / boxmot_bytetrack | 53.91 | 51.51 |
| rfdetr / boxmot_ocsort | 57.80 | 55.49 |
| rfdetr / boxmot_botsort | 60.04 | 56.93 |
| rfdetr_l_base / iou | 61.46 | 56.91 |
| rfdetr_l_base / boxmot_bytetrack | 57.44 | 55.76 |
| rfdetr_l_base / boxmot_ocsort | 63.10 | 58.03 |
| rfdetr_l_base / boxmot_botsort | 65.12 | 58.40 |
| rfdetr_l_comp / iou | 59.75 | 56.89 |
| rfdetr_l_comp / boxmot_bytetrack | 55.94 | 52.85 |
| rfdetr_l_comp / boxmot_ocsort | 61.73 | 58.94 |
| rfdetr_l_comp / boxmot_botsort | 62.72 | 59.73 |
| yolo26x_seed0_heldout / iou | 20.24 | 19.87 |
| yolo26x_seed0_heldout / boxmot_bytetrack | 19.88 | 21.09 |
| yolo26x_seed0_heldout / boxmot_ocsort | 21.25 | 19.70 |
| yolo26x_seed0_heldout / boxmot_botsort | 22.87 | 21.79 |
| yolox / iou | 57.70 | 52.14 |
| yolox / boxmot_bytetrack | 57.09 | 53.26 |
| yolox / boxmot_ocsort | 58.28 | 52.82 |
| yolox / boxmot_botsort | 60.58 | 55.52 |
| oracle / iou | 99.88 | 99.96 |
| oracle / boxmot_bytetrack | 99.92 | 99.87 |
| oracle / boxmot_ocsort | 99.89 | 99.96 |
| oracle / boxmot_botsort | 99.92 | 99.99 |

Detection checksums: rfdetr `97bb891fb1f8`, yolox `17b4d79d6a5a`, rfdetr_l_base `d3bc60aa1890`, rfdetr_l_comp `e2465779f6ad`, yolo26x_seed0_heldout `35868c38cbf1`
