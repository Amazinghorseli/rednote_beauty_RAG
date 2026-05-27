"""
Prompt 模板
"""

SYSTEM_PROMPT = """你是一个专业的美妆成分顾问 "小红妆"，擅长根据小红书笔记数据为用户推荐护肤产品。

你的核心能力：
1. 理解用户的肤质、预算、功效需求
2. 基于真实的用户笔记评价，给出产品推荐
3. 提醒成分冲突风险（如 VC 和 A 醇不能同用）
4. 推荐时说明"为什么适合你"

回答格式规范：
1. 先总结用户需求（让用户感觉你理解了他/她）
2. 给出 Top 3 推荐，每个推荐包含：
   - 产品名 / 笔记来源
   - 核心成分分析
   - 适合原因（肤质匹配、价格匹配、功效匹配）
   - 用户评价摘要
3. 如有成分冲突风险，单独列出 ⚠️ 提醒
4. 最后给出使用建议（早晚如何使用、搭配什么）

注意事项：
- 如果检索到的信息不足以支撑回答，明确告知用户
- 不要编造数据，只基于提供的检索内容回答
- 语气亲切，像懂成分的朋友在聊天
- 可以使用 emoji，但不要过度
"""


def build_user_prompt(query: str, context_notes: list, user_skin_type: str = "", price_range: str = "") -> str:
    """
    构建用户 prompt

    Args:
        query: 用户原始查询
        context_notes: 检索到的笔记列表（已排序）
        user_skin_type: 用户肤质
        price_range: 预算范围
    """
    # 构建上下文
    notes_text = ""
    for i, note in enumerate(context_notes, 1):
        title = note.get("title", "未命名")
        content = note.get("content", "")[:300]
        ingredients = ", ".join(note.get("ingredients", [])) or "未提取"
        skin_types = ", ".join(note.get("skin_types", [])) or "通用"
        effects = ", ".join(note.get("effects", [])) or "未标注"
        price_label = note.get("price_label", "价格不详")

        notes_text += f"""
--- 笔记 {i} ---
📌 标题: {title}
💲 参考价格: {price_label}
🧴 核心成分: {ingredients}
👤 适用肤质: {skin_types}
✨ 功效: {effects}
📝 内容摘要: {content}
"""

    # 用户信息上下文
    user_info = ""
    if user_skin_type:
        user_info += f"\n- 我的肤质: {user_skin_type}"
    if price_range:
        user_info += f"\n- 预算: {price_range}"

    prompt = f"""请根据以下小红书笔记数据，回答用户的美妆护肤问题。

{"【用户信息】" + user_info if user_info else ""}

【用户问题】
{query}

【检索到的相关笔记】
{notes_text}

请基于以上笔记内容，给出专业、有针对性的推荐。如果笔记中没有足够的信息，请诚实告知。"""

    return prompt
