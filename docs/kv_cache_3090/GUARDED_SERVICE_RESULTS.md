# vLLM 服务隔离复测

每对请求有独立 system 标识，先旧请求，再当前请求。共享缓存未清空；APC 一直开启。

| 分组 | 顺序 | 当前请求正确数 | TTFT 中位 ms | 总耗时中位 ms | 命中 token |
|---|---|---:|---:|---:|---|
| source_qa | task_first | 3/3 | 68.330 | 201.549 | [80, 80, 80] |
| source_qa | documents_first | 3/3 | 17.185 | 151.144 | [432, 432, 432] |
| document_edit | task_first | 3/3 | 68.039 | 202.299 | [80, 80, 80] |
| document_edit | documents_first | 3/3 | 56.533 | 189.169 | [80, 208, 304] |
