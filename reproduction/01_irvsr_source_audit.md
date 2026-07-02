# M3SVD IRVSR 源数据完整性审计

- 审计状态：`ok`
- 训练源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train_no_test_overlap`
- 测试源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test`
- 使用模态：`infrared_Enhance`、`visible_Enhance`
- 未使用模态：`infrared_noise`、`visible_Blur`
- 训练序列数：189
- 测试序列数：30
- 训练帧数：130270
- 测试帧数：22271
- train/test 重叠序列数：0
- `0112_1705` 是否仍在重叠中：False
- 错误数：0
- 机器可读 JSON：`/home/csusai2/桌面/M3S/reproduction/metrics/irvsr_source_audit.json`
- CSV：`/home/csusai2/桌面/M3S/reproduction/metrics/irvsr_source_audit.csv`

## 判定

源数据审计通过，可以固定 manifest。
