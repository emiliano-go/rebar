# Personal handwriting measurement: 20 writers, 10 held lines

Run on the registered `iam-handwriting-lines` subset.  For each writer, 50/200/500
marks came from lines before the held-back block; the last 10 usable lines were
never marked.  The general shape baseline is leave-one-writer-out over the other
19 writers.  CER ignores whitespace; this is shape-reader CER, not HTR output.

## Shape reader

| Writer | Held lines | Ref chars | General | 50 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| w000 | 10 | 356 | 0.6742 | 0.8174 | 0.8090 | 0.6657 |
| w150 | 10 | 357 | 0.7031 | 0.8123 | 0.7619 | 0.7255 |
| w151 | 10 | 382 | 0.7644 | 0.8639 | 0.8298 | 0.7827 |
| w152 | 10 | 339 | 0.7050 | 0.8466 | 0.7640 | 0.7080 |
| w153 | 10 | 345 | 0.6986 | 0.8203 | 0.7797 | 0.7420 |
| w154 | 10 | 333 | 0.6607 | 0.7838 | 0.6997 | 0.6486 |
| w332 | 10 | 364 | 0.7253 | 0.8242 | 0.7967 | 0.7665 |
| w333 | 10 | 296 | 0.5811 | 0.8142 | 0.7230 | 0.7162 |
| w334 | 10 | 408 | 0.6985 | 0.7892 | 0.7402 | 0.7083 |
| w335 | 10 | 427 | 0.6323 | 0.7845 | 0.7119 | 0.6323 |
| w336 | 10 | 435 | 0.5770 | 0.7310 | 0.6713 | 0.6184 |
| w339 | 10 | 353 | 0.6799 | 0.8159 | 0.7394 | 0.7167 |
| w340 | 10 | 422 | 0.5592 | 0.7393 | 0.6564 | 0.5782 |
| w341 | 10 | 337 | 0.7211 | 0.8665 | 0.7982 | 0.7359 |
| w342 | 10 | 382 | 0.6126 | 0.7539 | 0.6702 | 0.6309 |
| w344 | 10 | 365 | 0.7041 | 0.8219 | 0.7836 | 0.7315 |
| w551 | 10 | 342 | 0.7485 | 0.8801 | 0.8480 | 0.7719 |
| w635 | 10 | 413 | 0.6852 | 0.8378 | 0.7651 | 0.7361 |
| w670 | 10 | 324 | 0.7315 | 0.8642 | 0.7685 | 0.7500 |
| w671 | 10 | 298 | 0.6913 | 0.8087 | 0.7752 | 0.7181 |

## Full HTR pipeline

General HTR is the `before` reader; the conservative personal override is the `after` reader.

| Writer | HTR CER | 50 | 200 | 500 | mean HTR ms | mean read ms |
|---|---:|---:|---:|---:|---:|---:|
| w000 | 0.2349 | 0.2349 | 0.2349 | 0.2349 | 617.8 | 6.7 |
| w150 | 0.1452 | 0.1452 | 0.1452 | 0.1452 | 651.6 | 8.2 |
| w151 | 0.2706 | 0.2706 | 0.2706 | 0.2706 | 640.7 | 4.7 |
| w152 | 0.2195 | 0.2195 | 0.2195 | 0.2195 | 658.2 | 6.2 |
| w153 | 0.1647 | 0.1647 | 0.1647 | 0.1647 | 603.3 | 6.0 |
| w154 | 0.1250 | 0.1250 | 0.1250 | 0.1250 | 627.0 | 6.1 |
| w332 | 0.2227 | 0.2227 | 0.2227 | 0.2227 | 665.0 | 8.0 |
| w333 | 0.1311 | 0.1311 | 0.1311 | 0.1311 | 618.0 | 7.7 |
| w334 | 0.1179 | 0.1179 | 0.1179 | 0.1179 | 650.1 | 7.1 |
| w335 | 0.1179 | 0.1179 | 0.1179 | 0.1179 | 697.5 | 8.1 |
| w336 | 0.0653 | 0.0653 | 0.0653 | 0.0653 | 677.5 | 6.7 |
| w339 | 0.1885 | 0.1885 | 0.1885 | 0.1885 | 663.3 | 7.0 |
| w340 | 0.1008 | 0.1008 | 0.1008 | 0.1008 | 666.1 | 9.4 |
| w341 | 0.1311 | 0.1286 | 0.1311 | 0.1311 | 652.7 | 7.4 |
| w342 | 0.1102 | 0.1102 | 0.1102 | 0.1102 | 670.9 | 7.4 |
| w344 | 0.1435 | 0.1435 | 0.1435 | 0.1435 | 670.8 | 4.5 |
| w551 | 0.2000 | 0.1976 | 0.2000 | 0.2000 | 678.5 | 7.8 |
| w635 | 0.3260 | 0.3260 | 0.3260 | 0.3260 | 692.1 | 5.3 |
| w670 | 0.1709 | 0.1709 | 0.1709 | 0.1709 | 629.5 | 5.6 |
| w671 | 0.1444 | 0.1444 | 0.1444 | 0.1444 | 630.3 | 5.5 |

## Timing and memory

- Peak RSS: 389.1 MB
- Total measurement time: 181.04 s
- Maximum training time per checkpoint: 0.0600 s
- Shape-reader training and reading are CPU-only.

## Result

- Shape reader: at 500 marks only 2 of 20 writers improved over the general shape baseline; at 50 and 200 marks none did. The personal shape model is not better than the general shape reader on IAM cursive.

- Full pipeline: at 50 marks 2 of 20 writers improved (w341, w551), 18 were unchanged and none were worse. At 200 and 500 marks no writer changed. The personal model has not yet beaten TrOCR on any writer; the conservative override leaves confident general text alone.

- These numbers publish the failure required by the issue: this implementation does not beat TrOCR for most writers, and it does not claim to.
