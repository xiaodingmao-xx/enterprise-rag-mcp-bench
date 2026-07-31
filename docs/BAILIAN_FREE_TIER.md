# 百炼免费额度用完即停

该模式只会调用在本机配置中明确标记为
`confirmed_free_tier_only: true` 的模型。候选模型按免费额度到期时间排序；
当且仅当百炼返回 HTTP 403 且错误码为
`AllocationQuota.FreeTierOnly` 时，系统记录该模型已耗尽并自动尝试下一个候选。
其他 403、鉴权错误和业务错误都会立即返回，不会借机切换到可能付费的模型。

## 费用边界

应用侧路由不能代替百炼控制台的费用开关。使用模型前，必须在中国内地业务空间中
手动开启“免费额度用完即停”，再把相同模型的
`confirmed_free_tier_only` 改为 `true`。平台开关是最终费用保护；
本项目不会在免费候选耗尽后回退到普通付费模型。

公开的 `config/settings.example.yaml` 始终保持 `enabled: false`，所有候选均未确认。
真实 API Key 只能通过 `DASHSCOPE_API_KEY` 或未纳入 Git 的本机配置提供。

官方说明：

- [模型调用统计与免费额度用完即停](https://help.aliyun.com/zh/model-studio/model-usage-statistics)
- [百炼错误码](https://help.aliyun.com/zh/model-studio/error-code/)
- [文本向量 API](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api/)
- [Qwen OCR API](https://help.aliyun.com/zh/model-studio/qwen-vl-ocr-api-reference)

## 启用流程

1. 在百炼控制台逐个确认模型已开启“免费额度用完即停”。
2. 复制示例配置到本机的 `config/settings.yaml`。
3. 设置 `bailian_free_tier.enabled: true`。
4. 只把已在控制台确认的候选改为 `confirmed_free_tier_only: true`。
5. 设置环境变量 `DASHSCOPE_API_KEY`，不要把密钥写入仓库。

用户当前提供的状态中，文本生成候选与 `qwen3.5-ocr` 可被确认；
`qwen3.7-text-embedding` 和两个 Flash 文本模型仍显示“未开启”，因此不得标记为已确认。
视觉向量、Rerank、图像和视频生成模型不支持该开关，不在严格免费路由范围内。

OCR 还需要显式选择：

```yaml
ingestion:
  parsing:
    enhanced_pdf:
      ocr:
        enabled: true
        backend: "bailian_free_tier"
```

默认 `backend: "tesseract"` 保持纯本地运行。严格百炼 OCR 失败时不会回退到付费
Vision LLM。

## 查看和恢复单个候选

```powershell
python scripts/manage_free_tier_state.py status
python scripts/manage_free_tier_state.py clear `
  --capability text_generation `
  --model qwen3.7-max-2026-05-20
```

`clear` 必须同时指定能力和模型，只删除该条记录；工具不提供批量清空。
只有在控制台重新确认该模型仍有免费额度且开关仍开启后，才应清除耗尽状态。

## 小流量验证

真实调用测试必须标记为 `llm`，每项能力最多发出三次请求。本轮不对未确认的文本
Embedding 发起真实请求，也不运行完整公开数据集。
