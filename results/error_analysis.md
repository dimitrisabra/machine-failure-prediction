# Error analysis (10 wrong predictions of the main CNN on the test set)

| # | Kind | Machine | Fault | Step | Steps to failure | Risk |
|---|---|---|---|---|---|---|
| 1 | false alarm | 428 | bearing | 299 | never fails | 0.98 |
| 2 | false alarm | 19 | overheating | 133 | 28 | 0.96 |
| 3 | false alarm | 404 | overheating | 249 | never fails | 0.94 |
| 4 | false alarm | 404 | overheating | 291 | never fails | 0.93 |
| 5 | false alarm | 240 | overheating | 257 | 28 | 0.91 |
| 6 | missed failure | 349 | bearing | 162 | 24 | 0.21 |
| 7 | missed failure | 327 | overheating | 123 | 18 | 0.63 |
| 8 | missed failure | 262 | overheating | 291 | 13 | 0.73 |
| 9 | missed failure | 446 | electrical | 156 | 21 | 0.81 |
| 10 | missed failure | 198 | overheating | 246 | 3 | 0.87 |

## Groups

- false alarm on a machine that never fails: 3
- false alarm shortly before the at-risk period: 2
- missed failure early in the at-risk period: 4
- missed failure late in the at-risk period: 1
