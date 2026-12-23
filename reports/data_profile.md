# 数据画像与质量核查

复现：`python scripts/gen_data.py --seed 20260101 && python experiments/exp_data_profile.py`

## 1. 规模

| 数据集 | 规模 |
|---|---|
| 用户 D0 | 320 |
| 内容 | 60 |
| 交互 D1 | 5290（密度 0.2755） |
| 社交边 D3 | 971（同 group 边占 0.7642） |
| 文本 D2 | 900（词表 153 维 one-hot 字符特征） |
| 情境 D4 | 5290 行（hour/device/is_evening/is_weekend） |

## 2. 分布与质量

- 每用户交互数：min=0，P25=6.0，中位数=11.0，P75=23.0，max=60，均值=16.53（长尾：10 名用户交互 <3）。
- 每物品交互数：min=61，中位数=95.0，max=121。
- 误点噪声 is_noise：264 / 5290 = 4.99%（任务书 5%）。
- 社交图：平均度 6.07，度范围 [1, 15]，边权范围 [0.3, 0.999]，全部为带权无向边。
- 文本标签：{'privacy': 140, 'abuse': 170, 'ad': 190, 'normal': 400}；标注来源 {'groupA': 824, 'groupB': 76}，第二标注组占 8.44%。
- 标注一致性/噪声：groupB 76 条文本被换成其他类模板但保留原标签，构成约 8.4% 的标签噪声，分类准确率理论上限约 0.916；逻辑回归在测试集上 0.9167 的准确率已接近该上限，说明继续堆模型收益有限，重点应放在证据可回溯与可解释性。
- 情境特征：晚间(>=18 点) 1333 行（25.2%），周末 1481 行（28.0%），设备分布 {'ios': 1799, 'android': 1445, 'web': 2046}。
- 数据质量：缺失值 0，重复用户-物品对 0，重复文本 779（同一模板+话题可能重复），无交互用户 1 名，时间范围 2026-03-01 00:00:00 ~ 2028-06-17 23:00:00。

## 3. 字段与预处理约定

| 文件 | 字段 | 用途 |
|---|---|---|
| users.csv | user_id, age, dept, device, group_id, signup_day | 用户画像、ARI 外部校验 |
| items.csv | item_id, title, category, owner_id, created_ts | 内容属性、推荐理由中的类别/来源 |
| interactions.csv | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | D1，构 0/1 隐式反馈矩阵 |
| social.csv | src, dst, weight | D3，构带权无向社交矩阵 W |
| texts.csv | text_id, text, label, label_source | D2，字符词袋 153 维计数特征 |
| context.csv | user_id, item_id, hour, device, is_evening, is_weekend | D4，情境特征（未参与主模型，供扩展） |

- 时间字段说明：`ts` 由 `gen_data.py` 以 `base + timedelta(hours=randint(0, 60*24*14))` 生成，实际跨度约 840 天（2026-03-01 00:00:00 ~ 2028-06-17 23:00:00），而非字面上的 14 天；这属于基线生成器的时间单位写法问题，为保持与给定数据一致不做改动，也不影响交互矩阵与留出协议。

- 预处理：交互一律按 0/1 隐式反馈；文本按字符计数构造 153 维词袋；聚类特征为用户交互行 L2 归一化；推荐评测按用户留出 20% 交互并排除训练集已交互物品。
