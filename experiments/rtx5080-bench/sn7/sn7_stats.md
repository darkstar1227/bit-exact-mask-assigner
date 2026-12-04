
## full (imgsz 1024; anchors 21504; prototype grid 65536)
| split | images | empty images | instances | per image mean | median | p95 | max | >2000 | small % | medium % | large % | median area px2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 96 | 0 | 438026 | 4562.8 | 3062 | 13938 | 16329 | 66 | 100.0 | 0.0 | 0.0 | 8 |
| val | 24 | 0 | 158405 | 6600.2 | 6047 | 15405 | 16700 | 18 | 100.0 | 0.0 | 0.0 | 8 |

Peak memory estimate (train split counts), GiB; assigner / mask loss / total:
| batch | G typical | G worst | typical (fp32) | worst (fp32) | worst (amp, mask part halved) |
|---|---|---|---|---|---|
| 1 | 6844 | 55750 | 4.4 + 13.4 = 17.8 | 35.7 + 21.0 = 56.7 | 35.7 + 10.5 = 46.2 |
| 2 | 6844 | 55750 | 8.8 + 26.7 = 35.5 | 71.5 + 42.0 = 113.5 | 71.5 + 21.0 = 92.5 |
| 4 | 6844 | 55750 | 17.5 + 53.5 = 71.0 | 142.9 + 84.0 = 226.9 | 142.9 + 42.0 = 184.9 |
| 8 | 6844 | 55750 | 35.1 + 106.9 = 142.0 | 285.8 + 168.0 = 453.8 | 285.8 + 84.0 = 369.8 |

## tiles512 (imgsz 512; anchors 5376; prototype grid 16384)
| split | images | empty images | instances | per image mean | median | p95 | max | >2000 | small % | medium % | large % | median area px2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 384 | 4 | 439008 | 1143.2 | 611 | 4310 | 12168 | 64 | 100.0 | 0.0 | 0.0 | 8 |
| val | 96 | 0 | 158547 | 1651.5 | 1214 | 4199 | 8265 | 30 | 100.0 | 0.0 | 0.0 | 8 |

Peak memory estimate (train split counts), GiB; assigner / mask loss / total:
| batch | G typical | G worst | typical (fp32) | worst (fp32) | worst (amp, mask part halved) |
|---|---|---|---|---|---|
| 1 | 1715 | 17238 | 0.3 + 0.8 = 1.1 | 2.8 + 1.3 = 4.1 | 2.8 + 0.7 = 3.4 |
| 2 | 1715 | 17238 | 0.5 + 1.7 = 2.2 | 5.5 + 2.6 = 8.1 | 5.5 + 1.3 = 6.8 |
| 4 | 1715 | 17238 | 1.1 + 3.3 = 4.4 | 11.0 + 5.3 = 16.3 | 11.0 + 2.6 = 13.7 |
| 8 | 1715 | 17238 | 2.2 + 6.7 = 8.9 | 22.1 + 10.5 = 32.6 | 22.1 + 5.3 = 27.3 |
