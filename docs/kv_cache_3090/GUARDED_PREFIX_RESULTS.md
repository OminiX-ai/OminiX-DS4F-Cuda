# 第四轮：前缀组织与保守回退实测

加速比为各题相对同提示词顺序的完整重算比值再取中位数。保留所有失败，首次旧缓存构建另计。

| 方法 | 正确/总数 | Prefill 中位 ms | 同顺序配对加速比 | 生成总时间中位 ms（单次） |
|---|---:|---:|---:|---:|
| task_first_full | 25/27 | 71.675 | 1.000 | 310.850 |
| task_first_guarded | 25/27 | 71.613 | 1.000 | 315.011 |
| documents_first_full | 27/27 | 71.646 | 1.000 | 315.375 |
| documents_first_guarded | 27/27 | 28.810 | 2.437 | 267.199 |

| 分组 | 方法 | 正确/总数 | Prefill 中位 ms | 配对加速比 | 复用 token |
|---|---|---:|---:|---:|---|
| document_edit | task_first_full | 6/6 | 71.682 | 1.000 | [0, 0, 0, 0, 0, 0] |
| document_edit | task_first_guarded | 6/6 | 71.636 | 1.000 | [0, 0, 0, 0, 0, 0] |
| document_edit | documents_first_full | 6/6 | 71.650 | 1.000 | [0, 0, 0, 0, 0, 0] |
| document_edit | documents_first_guarded | 6/6 | 65.580 | 1.093 | [0, 256, 160, 0, 256, 160] |
| fictional_override | task_first_full | 6/6 | 72.065 | 1.000 | [0, 0, 0, 0, 0, 0] |
| fictional_override | task_first_guarded | 6/6 | 72.091 | 1.000 | [0, 0, 0, 0, 0, 0] |
| fictional_override | documents_first_full | 6/6 | 72.179 | 1.000 | [0, 0, 0, 0, 0, 0] |
| fictional_override | documents_first_guarded | 6/6 | 29.289 | 2.461 | [384, 384, 384, 384, 384, 384] |
| identical_request | task_first_full | 1/1 | 75.518 | 1.000 | [0] |
| identical_request | task_first_guarded | 1/1 | 28.606 | 2.640 | [416] |
| identical_request | documents_first_full | 1/1 | 75.508 | 1.000 | [0] |
| identical_request | documents_first_guarded | 1/1 | 28.604 | 2.640 | [416] |
| identity_guard | task_first_full | 1/2 | 72.083 | 1.000 | [0, 0] |
| identity_guard | task_first_guarded | 1/2 | 71.966 | 1.002 | [0, 0] |
| identity_guard | documents_first_full | 2/2 | 72.058 | 1.000 | [0, 0] |
| identity_guard | documents_first_guarded | 2/2 | 71.873 | 1.003 | [0, 0] |
| source_qa | task_first_full | 11/12 | 70.152 | 1.000 | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] |
| source_qa | task_first_guarded | 11/12 | 70.148 | 0.999 | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] |
| source_qa | documents_first_full | 12/12 | 70.107 | 1.000 | [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] |
| source_qa | documents_first_guarded | 12/12 | 28.623 | 2.449 | [384, 384, 384, 384, 384, 384, 384, 384, 384, 384, 384, 384] |

## 失败记录

- 案例 9，task_first_full：期望 `Discovery`，实际 `Ariane 5`。
- 案例 9，task_first_guarded：期望 `Discovery`，实际 `Ariane 5`。
- 案例 25，task_first_full：期望 `Discovery`，实际 `Ariane 5`。
- 案例 25，task_first_guarded：期望 `Discovery`，实际 `Ariane 5`。

PASS: 27x4 complete; token/identity decisions independently recomputed
