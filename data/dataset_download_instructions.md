# Getting the raw datasets

The raw files are not redistributed here. Download them from their publishers and place them as below.

```
data/raw/NSL-KDD/KDDTrain+.txt
data/raw/NSL-KDD/KDDTest+.txt
data/raw/UNSW-NB15/UNSW-NB15_1.csv
data/raw/UNSW-NB15/UNSW-NB15_2.csv
data/raw/UNSW-NB15/UNSW-NB15_3.csv
data/raw/UNSW-NB15/UNSW-NB15_4.csv
```

- NSL-KDD: Canadian Institute for Cybersecurity, University of New Brunswick (search "NSL-KDD dataset UNB").
- UNSW-NB15: UNSW Canberra Cyber (search "UNSW-NB15 dataset"); use the four full CSV parts, not the train/test
  subsets.

## Verify before running

Every script checks these hashes and refuses to run on a different file.

| File | SHA-256 | Bytes |
|---|---|---|
| KDDTrain+.txt | 1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95 | 19,109,424 |
| UNSW-NB15_1.csv | 7d851bbeabd27894ce39c8e78835c73341fc946652fb7743b9eff193b55eb511 | 168,979,718 |
| UNSW-NB15_2.csv | 6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8 | 165,221,021 |
| UNSW-NB15_3.csv | ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640 | 154,588,103 |
| UNSW-NB15_4.csv | cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a | 97,588,754 |

| KDDTest+.txt | fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84 | |

The KDDTest+ hash is the one recorded with every KDDTest+ result (`kddtest_sha256` in
`results/paper_experiments/kddtest/*.json`).

Windows: `certutil -hashfile KDDTrain+.txt SHA256` · Linux/macOS: `sha256sum KDDTrain+.txt`
