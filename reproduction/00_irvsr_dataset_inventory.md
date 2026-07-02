# M3SVD IRVSR 数据源清单

- 当前工作目录：`/home/csusai2/桌面/M3S`
- 训练源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train_no_test_overlap`
- 测试源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test`
- 本阶段使用模态：`infrared_Enhance`、`visible_Enhance`
- 本阶段禁用模态：`infrared_noise`、`visible_Blur`

| split | modality | exists | sequence_count | frame_count | modality_dir_is_symlink |
|---|---|---:|---:|---:|---:|
| train_source | infrared_Enhance | True | 189 | 130270 | False |
| train_source | visible_Enhance | True | 189 | 130270 | False |
| test_source | infrared_Enhance | True | 30 | 22271 | False |
| test_source | visible_Enhance | True | 30 | 22271 | False |
