# Retrieval config matrix v1

Retrieval metrics only, over the whole golden set; metrics are @k with k = the config's top_k.
Unanswerable cases have no relevant sections and are left out of every mean.
Best grid config (highest recall@5, ndcg@5 breaks ties): `c2000-bge-m3-hybrid-k5`. Baseline: `c1000-bge-m3-dense-k5`.
Elapsed wall time: 500 s.

## all

| Config | k | Index build (s) | Hit | Recall | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c500-bge-m3-dense-k5 | 5 | 56 | 0.647 | 0.626 | 0.496 | 0.523 |
| c500-bge-m3-hybrid-k5 | 5 | 53 | 0.765 | 0.723 | 0.591 | 0.612 |
| c1000-bge-m3-dense-k5 (baseline) | 5 | 37 | 0.681 | 0.664 | 0.528 | 0.554 |
| c1000-bge-m3-hybrid-k5 | 5 | 39 | 0.807 | 0.777 | 0.620 | 0.651 |
| c2000-bge-m3-dense-k5 | 5 | 32 | 0.697 | 0.681 | 0.536 | 0.564 |
| c2000-bge-m3-hybrid-k5 | 5 | 34 | 0.807 | 0.786 | 0.626 | 0.658 |
| c500-nomic-embed-text-dense-k5 | 5 | 31 | 0.630 | 0.601 | 0.455 | 0.482 |
| c500-nomic-embed-text-hybrid-k5 | 5 | 38 | 0.765 | 0.718 | 0.573 | 0.594 |
| c1000-nomic-embed-text-dense-k5 | 5 | 19 | 0.630 | 0.597 | 0.433 | 0.465 |
| c1000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.773 | 0.739 | 0.556 | 0.591 |
| c2000-nomic-embed-text-dense-k5 | 5 | 18 | 0.655 | 0.618 | 0.456 | 0.487 |
| c2000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.765 | 0.735 | 0.567 | 0.598 |
| c2000-bge-m3-hybrid-k3 | 3 | reused | 0.672 | 0.651 | 0.591 | 0.598 |
| c2000-bge-m3-hybrid-k10 | 10 | reused | 0.866 | 0.832 | 0.639 | 0.679 |

## factual

| Config | k | Index build (s) | Hit | Recall | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c500-bge-m3-dense-k5 | 5 | 56 | 0.714 | 0.714 | 0.543 | 0.586 |
| c500-bge-m3-hybrid-k5 | 5 | 53 | 0.871 | 0.871 | 0.667 | 0.718 |
| c1000-bge-m3-dense-k5 (baseline) | 5 | 37 | 0.743 | 0.743 | 0.558 | 0.605 |
| c1000-bge-m3-hybrid-k5 | 5 | 39 | 0.900 | 0.900 | 0.694 | 0.745 |
| c2000-bge-m3-dense-k5 | 5 | 32 | 0.771 | 0.771 | 0.566 | 0.618 |
| c2000-bge-m3-hybrid-k5 | 5 | 34 | 0.914 | 0.914 | 0.704 | 0.756 |
| c500-nomic-embed-text-dense-k5 | 5 | 31 | 0.743 | 0.743 | 0.525 | 0.580 |
| c500-nomic-embed-text-hybrid-k5 | 5 | 38 | 0.871 | 0.871 | 0.665 | 0.716 |
| c1000-nomic-embed-text-dense-k5 | 5 | 19 | 0.729 | 0.729 | 0.495 | 0.554 |
| c1000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.900 | 0.900 | 0.663 | 0.722 |
| c2000-nomic-embed-text-dense-k5 | 5 | 18 | 0.757 | 0.757 | 0.523 | 0.582 |
| c2000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.900 | 0.900 | 0.661 | 0.721 |
| c2000-bge-m3-hybrid-k3 | 3 | reused | 0.757 | 0.757 | 0.660 | 0.685 |
| c2000-bge-m3-hybrid-k10 | 10 | reused | 0.957 | 0.957 | 0.718 | 0.776 |

## multi_hop

| Config | k | Index build (s) | Hit | Recall | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c500-bge-m3-dense-k5 | 5 | 56 | 0.619 | 0.500 | 0.460 | 0.438 |
| c500-bge-m3-hybrid-k5 | 5 | 53 | 0.857 | 0.619 | 0.609 | 0.544 |
| c1000-bge-m3-dense-k5 (baseline) | 5 | 37 | 0.619 | 0.524 | 0.532 | 0.484 |
| c1000-bge-m3-hybrid-k5 | 5 | 39 | 0.857 | 0.690 | 0.634 | 0.602 |
| c2000-bge-m3-dense-k5 | 5 | 32 | 0.619 | 0.524 | 0.532 | 0.484 |
| c2000-bge-m3-hybrid-k5 | 5 | 34 | 0.762 | 0.643 | 0.609 | 0.576 |
| c500-nomic-embed-text-dense-k5 | 5 | 31 | 0.667 | 0.500 | 0.486 | 0.436 |
| c500-nomic-embed-text-hybrid-k5 | 5 | 38 | 0.905 | 0.643 | 0.680 | 0.584 |
| c1000-nomic-embed-text-dense-k5 | 5 | 19 | 0.714 | 0.524 | 0.495 | 0.447 |
| c1000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.905 | 0.714 | 0.639 | 0.594 |
| c2000-nomic-embed-text-dense-k5 | 5 | 18 | 0.762 | 0.548 | 0.505 | 0.462 |
| c2000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.857 | 0.690 | 0.631 | 0.583 |
| c2000-bge-m3-hybrid-k3 | 3 | reused | 0.667 | 0.548 | 0.587 | 0.527 |
| c2000-bge-m3-hybrid-k10 | 10 | reused | 0.952 | 0.762 | 0.635 | 0.623 |

## cross_lingual

| Config | k | Index build (s) | Hit | Recall | MRR | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c500-bge-m3-dense-k5 | 5 | 56 | 0.500 | 0.500 | 0.405 | 0.428 |
| c500-bge-m3-hybrid-k5 | 5 | 53 | 0.429 | 0.429 | 0.387 | 0.398 |
| c1000-bge-m3-dense-k5 (baseline) | 5 | 37 | 0.571 | 0.571 | 0.449 | 0.481 |
| c1000-bge-m3-hybrid-k5 | 5 | 39 | 0.536 | 0.536 | 0.424 | 0.452 |
| c2000-bge-m3-dense-k5 | 5 | 32 | 0.571 | 0.571 | 0.464 | 0.491 |
| c2000-bge-m3-hybrid-k5 | 5 | 34 | 0.571 | 0.571 | 0.446 | 0.476 |
| c500-nomic-embed-text-dense-k5 | 5 | 31 | 0.321 | 0.321 | 0.256 | 0.273 |
| c500-nomic-embed-text-hybrid-k5 | 5 | 38 | 0.393 | 0.393 | 0.263 | 0.296 |
| c1000-nomic-embed-text-dense-k5 | 5 | 19 | 0.321 | 0.321 | 0.233 | 0.255 |
| c1000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.357 | 0.357 | 0.227 | 0.260 |
| c2000-nomic-embed-text-dense-k5 | 5 | 18 | 0.321 | 0.321 | 0.251 | 0.268 |
| c2000-nomic-embed-text-hybrid-k5 | 5 | 21 | 0.357 | 0.357 | 0.284 | 0.302 |
| c2000-bge-m3-hybrid-k3 | 3 | reused | 0.464 | 0.464 | 0.423 | 0.433 |
| c2000-bge-m3-hybrid-k10 | 10 | reused | 0.571 | 0.571 | 0.446 | 0.476 |
