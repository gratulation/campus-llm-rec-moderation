# 可解释性核验报告

- 对象：全部 320 名用户，每人 k=10（优化后的推荐服务）
- 推荐总数 3079，其中个性化推荐 3079（相似度依据 3069，冷门回退依据 10）
- 逐项核验全部通过的用户：320/320（100.0%），违规项 0 条
- 复现：`python experiments/exp_explain.py`；明细：`reports/explain_check.json`（耗时 0.03s）

## 核验规则

1. 推荐物品不能出现在该用户的交互历史中；
2. `basis.source_item_id` 必须是该用户交互过的物品；
3. `basis.similarity` 必须等于物品余弦相似度矩阵 `ItemKNN.S_[source, item]`（四位小数，容差 1e-3）；
4. `basis.category_match` 与两物品类别是否相同一致，`basis_text` 中必须出现来源物品标题；
5. 每条推荐必须有非空 `reason`（批量解释生成或本地模板）。

## 示例

### 用户 u0008

| 推荐物品 | 理由 | 可核验依据文本 | basis |
|---|---|---|---|
| 内容31 (i0031) | 因为你关注《内容51》所在的课程资料内容，所以为你推荐《内容31》 | 你曾浏览《内容51》（课程资料），与本条物品余弦相似度 0.64，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0051', 'source_title': '内容51', 'source_category': '课程资料', 'similarity': 0.639, 'category_match': True}` |
| 内容30 (i0030) | 因为你关注《内容35》所在的讲座信息内容，所以为你推荐《内容30》 | 你曾浏览《内容35》（讲座信息），与本条物品余弦相似度 0.74，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0035', 'source_title': '内容35', 'source_category': '讲座信息', 'similarity': 0.7385, 'category_match': True}` |
| 内容22 (i0022) | 因为你关注《内容32》所在的社团活动内容，所以为你推荐《内容22》 | 你曾浏览《内容32》（社团活动），与本条物品余弦相似度 0.68，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0032', 'source_title': '内容32', 'source_category': '社团活动', 'similarity': 0.6772, 'category_match': True}` |

### 用户 u0010

| 推荐物品 | 理由 | 可核验依据文本 | basis |
|---|---|---|---|
| 内容21 (i0021) | 因为你关注《内容51》所在的课程资料内容，所以为你推荐《内容21》 | 你曾浏览《内容51》（课程资料），与本条物品余弦相似度 0.65，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0051', 'source_title': '内容51', 'source_category': '课程资料', 'similarity': 0.6531, 'category_match': True}` |
| 内容14 (i0014) | 因为你关注《内容18》所在的二手交易内容，所以为你推荐《内容14》 | 你曾浏览《内容18》（二手交易），与本条物品余弦相似度 0.69 | `{'type': 'item_similarity', 'source_item_id': 'i0018', 'source_title': '内容18', 'source_category': '二手交易', 'similarity': 0.6939, 'category_match': False}` |
| 内容11 (i0011) | 因为你关注《内容26》所在的课程资料内容，所以为你推荐《内容11》 | 你曾浏览《内容26》（课程资料），与本条物品余弦相似度 0.66，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0026', 'source_title': '内容26', 'source_category': '课程资料', 'similarity': 0.664, 'category_match': True}` |

### 用户 u0020

| 推荐物品 | 理由 | 可核验依据文本 | basis |
|---|---|---|---|
| 内容42 (i0042) | 因为你关注《内容7》所在的社团活动内容，所以为你推荐《内容42》 | 你曾浏览《内容7》（社团活动），与本条物品余弦相似度 0.65，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0007', 'source_title': '内容7', 'source_category': '社团活动', 'similarity': 0.6528, 'category_match': True}` |
| 内容31 (i0031) | 因为你关注《内容16》所在的课程资料内容，所以为你推荐《内容31》 | 你曾浏览《内容16》（课程资料），与本条物品余弦相似度 0.61，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0016', 'source_title': '内容16', 'source_category': '课程资料', 'similarity': 0.6082, 'category_match': True}` |
| 内容55 (i0055) | 因为你关注《内容40》所在的讲座信息内容，所以为你推荐《内容55》 | 你曾浏览《内容40》（讲座信息），与本条物品余弦相似度 0.66，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0040', 'source_title': '内容40', 'source_category': '讲座信息', 'similarity': 0.6639, 'category_match': True}` |

### 用户 u0100

| 推荐物品 | 理由 | 可核验依据文本 | basis |
|---|---|---|---|
| 内容8 (i0008) | 因为你关注《内容59》所在的失物招领内容，所以为你推荐《内容8》 | 你曾浏览《内容59》（失物招领），与本条物品余弦相似度 0.71 | `{'type': 'item_similarity', 'source_item_id': 'i0059', 'source_title': '内容59', 'source_category': '失物招领', 'similarity': 0.7055, 'category_match': False}` |
| 内容4 (i0004) | 因为你关注《内容23》所在的二手交易内容，所以为你推荐《内容4》 | 你曾浏览《内容23》（二手交易），与本条物品余弦相似度 0.71 | `{'type': 'item_similarity', 'source_item_id': 'i0023', 'source_title': '内容23', 'source_category': '二手交易', 'similarity': 0.7072, 'category_match': False}` |
| 内容34 (i0034) | 因为你关注《内容29》所在的失物招领内容，所以为你推荐《内容34》 | 你曾浏览《内容29》（失物招领），与本条物品余弦相似度 0.68，同类别 | `{'type': 'item_similarity', 'source_item_id': 'i0029', 'source_title': '内容29', 'source_category': '失物招领', 'similarity': 0.684, 'category_match': True}` |

### 用户 u0320

| 推荐物品 | 理由 | 可核验依据文本 | basis |
|---|---|---|---|
| 内容1 (i0001) | 因为你关注全站热门的课程资料内容，所以为你推荐《内容1》 | 暂无历史行为，按全站热度排序（课程资料） | `{'type': 'popularity', 'note': '该用户暂无可用历史行为，按全站热度推荐'}` |
| 内容2 (i0002) | 因为你关注全站热门的社团活动内容，所以为你推荐《内容2》 | 暂无历史行为，按全站热度排序（社团活动） | `{'type': 'popularity', 'note': '该用户暂无可用历史行为，按全站热度推荐'}` |
| 内容3 (i0003) | 因为你关注全站热门的二手交易内容，所以为你推荐《内容3》 | 暂无历史行为，按全站热度排序（二手交易） | `{'type': 'popularity', 'note': '该用户暂无可用历史行为，按全站热度推荐'}` |
