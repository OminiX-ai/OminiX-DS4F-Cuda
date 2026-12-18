# 第三轮：实际稀疏重算与可评分问答

18 个小样本问答，每种方法真实生成答案；质量分母为 18 个问题。性能不包含新前缀 C 和旧缓存的构建。

| 方法 | 正确/总数 | 资料问答 | 虚构覆盖 | Prefill 中位 ms | 配对加速比中位数 | 首答案 token 平均 KL |
|---|---:|---:|---:|---:|---:|---:|
| exact | 18/18 | 12/12 | 6/6 | 77.588 | 1.000 | 0.000942 |
| exact_split | 18/18 | 12/12 | 6/6 | 90.110 | 0.861 | 0.000000 |
| stale | 6/18 | 0/12 | 6/6 | 28.665 | 2.690 | 10.192445 |
| replay128 | 10/18 | 4/12 | 6/6 | 55.946 | 1.382 | 7.944757 |
| sparse_first128 | 10/18 | 4/12 | 6/6 | 54.723 | 1.412 | 7.944757 |
| sparse_random128 | 7/18 | 1/12 | 6/6 | 54.785 | 1.410 | 8.964272 |
| sparse_lexical128 | 10/18 | 4/12 | 6/6 | 55.312 | 1.396 | 7.646711 |
| sparse_lexical256 | 14/18 | 8/12 | 6/6 | 67.777 | 1.150 | 2.976299 |
| sparse_all | 18/18 | 12/12 | 6/6 | 89.366 | 0.871 | 0.000000 |

## 全部失败答案

| 案例 | 方法 | 标准答案 | 实际答案 | EOS |
|---|---|---|---|---|
| 0 | stale | 1969-07-16 | 1990-04-24 | True |
| 0 | sparse_random128 | 1969-07-16 | 1990-04-24 | True |
| 1 | stale | Saturn V | Space Shuttle Discovery. | True |
| 1 | sparse_random128 | Saturn V | Space Shuttle Discovery. | True |
| 2 | stale | 1990-04-24 | 2021-12-25 | True |
| 2 | replay128 | 1990-04-24 | 2021-12-25 | True |
| 2 | sparse_first128 | 1990-04-24 | 2021-12-25 | True |
| 2 | sparse_random128 | 1990-04-24 | 2021-12-25 | True |
| 2 | sparse_lexical128 | 1990-04-24 | 2021-12-25 | True |
| 3 | stale | Discovery | Ariane 5 | True |
| 3 | replay128 | Discovery | Ariane 5 | True |
| 3 | sparse_first128 | Discovery | Ariane 5 | True |
| 3 | sparse_random128 | Discovery | Ariane 5 | True |
| 3 | sparse_lexical128 | Discovery | Ariane 5 | True |
| 3 | sparse_lexical256 | Discovery | Ariane 5 | True |
| 4 | stale | 2021-12-25 | 1969-07-16 | True |
| 4 | sparse_random128 | 2021-12-25 | 1969-07-16 | True |
| 5 | stale | Ariane 5 | Saturn V | True |
| 5 | replay128 | Ariane 5 | Webb | True |
| 5 | sparse_first128 | Ariane 5 | Webb | True |
| 5 | sparse_random128 | Ariane 5 | Saturn V | True |
| 5 | sparse_lexical128 | Ariane 5 | Saturn V | True |
| 5 | sparse_lexical256 | Ariane 5 | Saturn V | True |
| 6 | stale | 1969-07-16 | 1990-04-24 | True |
| 7 | stale | Saturn V | Space Shuttle Discovery. | True |
| 7 | replay128 | Saturn V | Space Shuttle Discovery. | True |
| 7 | sparse_first128 | Saturn V | Space Shuttle Discovery. | True |
| 7 | sparse_random128 | Saturn V | Space Shuttle Discovery. | True |
| 7 | sparse_lexical128 | Saturn V | Space Shuttle Discovery. | True |
| 7 | sparse_lexical256 | Saturn V | Space Shuttle Discovery. | True |
| 8 | stale | 1990-04-24 | 2021-12-25 | True |
| 8 | replay128 | 1990-04-24 | 2021-12-25 | True |
| 8 | sparse_first128 | 1990-04-24 | 2021-12-25 | True |
| 8 | sparse_random128 | 1990-04-24 | 2021-12-25 | True |
| 8 | sparse_lexical128 | 1990-04-24 | 2021-12-25 | True |
| 8 | sparse_lexical256 | 1990-04-24 | 2021-12-25 | True |
| 9 | stale | Discovery | Ariane 5 | True |
| 9 | replay128 | Discovery | Ariane 5 | True |
| 9 | sparse_first128 | Discovery | Ariane 5 | True |
| 9 | sparse_random128 | Discovery | Ariane 5 | True |
| 9 | sparse_lexical128 | Discovery | Ariane 5 | True |
| 10 | stale | 2021-12-25 | 1969-07-16 | True |
| 10 | replay128 | 2021-12-25 | 1969-07-16 | True |
| 10 | sparse_first128 | 2021-12-25 | 1969-07-16 | True |
| 10 | sparse_random128 | 2021-12-25 | 1969-07-16 | True |
| 10 | sparse_lexical128 | 2021-12-25 | 1969-07-16 | True |
| 11 | stale | Ariane 5 | Saturn V | True |
| 11 | replay128 | Ariane 5 | Saturn V | True |
| 11 | sparse_first128 | Ariane 5 | Saturn V | True |
| 11 | sparse_random128 | Ariane 5 | Saturn V | True |
| 11 | sparse_lexical128 | Ariane 5 | Saturn V | True |

PASS: 18x9 complete, full-selection/future-mask controls, actual sparse row counts
