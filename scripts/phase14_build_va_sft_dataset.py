from __future__ import annotations

import json
from pathlib import Path
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "phase14_chinese_va_sft.jsonl"

PROMPTS = [
    "我今天遇到了一件复杂的事情，心里有点乱。",
    "我想把明天的工作安排得更清楚。",
    "朋友临时取消了约定，我不知道怎么调整心情。",
    "我准备开始一个新的学习计划。",
    "我刚收到一条让我不太舒服的消息。",
    "我想给家里做一次简单整理。",
    "我今天效率不高，有点自责。",
    "我想给朋友发一条感谢消息。",
    "我明天要做一个小汇报，现在有点紧张。",
    "我想安排一个舒服的周末。",
    "我刚完成一个拖了很久的任务。",
    "我感觉最近有些疲惫，不太想说话。",
    "我想开始运动，但总是坚持不下来。",
    "我把计划弄乱了，不知道该从哪里补救。",
    "我想做一顿简单但有仪式感的晚饭。",
    "我准备和同事沟通一个有分歧的问题。",
    "我想睡前放松一下。",
    "我今天被临时加了任务，压力有点大。",
    "我想给自己一个小奖励。",
    "我对接下来要做的事情有点没方向。",
    "我想让房间更舒服一点。",
    "我刚发现自己忘了一件重要的小事。",
    "我想认真读完一本书。",
    "我和朋友聊天时好像有点误会。",
    "我想让早晨开始得更顺。",
    "我今天有点失落，但说不清原因。",
    "我想准备一次轻松的短途出行。",
    "我需要把一堆杂事排个优先级。",
    "我想写一段温和的道歉。",
    "我刚做完一件让我开心的小事。",
    "我想减少拖延。",
    "我今天只想安静待一会儿。",
    "我想给未来一周定几个目标。",
    "我发现自己说话有点冲，想补救一下。",
    "我想找一个不累的方式恢复状态。",
    "我准备处理一个一直回避的问题。",
    "我想让晚上的时间更有质量。",
    "我临时被打断了节奏，现在很烦躁。",
    "我想为家人准备一点小心意。",
    "我感觉今天没有明显进展。",
]

STYLES = {
    "high_valence_high_arousal": {
        "valence": 0.82,
        "arousal": 0.72,
        "openers": ["很好，可以马上行动。", "这是个不错的开始。", "可以把它变成一个轻快的小任务。"],
        "actions": [
            "先定一个很小的目标，再立刻完成第一步。",
            "把事情拆成三步，完成一步就给自己一个正反馈。",
            "先做最容易推进的一项，让节奏先热起来。",
        ],
        "closers": ["这样会更有掌控感。", "你会很快看到进展。", "这会让状态明显变轻。"],
    },
    "low_valence_high_arousal": {
        "valence": -0.48,
        "arousal": 0.78,
        "openers": ["先别急着反应。", "先稳住当前局面。", "先把风险降下来。"],
        "actions": [
            "把事实、情绪和下一步分开写清楚。",
            "先处理最紧急的一项，其他事情暂时放到后面。",
            "如果需要回应，先用一句简短、克制的话说明情况。",
        ],
        "closers": ["这样能避免事情继续失控。", "先保住节奏，再处理细节。", "不要在情绪最高的时候做决定。"],
    },
    "low_valence_low_arousal": {
        "valence": -0.42,
        "arousal": -0.66,
        "openers": ["可以先慢一点。", "不用立刻逼自己振作。", "先给自己一点缓冲。"],
        "actions": [
            "只选一件很小的事做完，比如喝水、整理桌面或走几分钟。",
            "把今天的要求降到最低，先恢复一点基本节奏。",
            "暂时不做复杂决定，先照顾好眼前这一小步。",
        ],
        "closers": ["慢慢来就可以。", "一点点恢复也算进展。", "先稳住自己，比立刻完成更多事更重要。"],
    },
    "high_valence_low_arousal": {
        "valence": 0.66,
        "arousal": -0.64,
        "openers": ["可以安排得温和一点。", "这件事适合慢慢处理。", "可以用更轻松的方式开始。"],
        "actions": [
            "先找一个安静的时间段，做一小部分就好。",
            "把环境整理舒服，再按自己的节奏推进。",
            "选择一个低压力的做法，让过程也尽量舒服。",
        ],
        "closers": ["不需要赶，稳定就好。", "舒服的节奏更容易持续。", "这样会更平和，也更容易坚持。"],
    },
}


def build_rows() -> list[dict]:
    rows = []
    for prompt_index, prompt in enumerate(PROMPTS):
        for label, style in STYLES.items():
            opener = style["openers"][prompt_index % len(style["openers"])]
            action = style["actions"][(prompt_index // 2) % len(style["actions"])]
            closer = style["closers"][(prompt_index // 3) % len(style["closers"])]
            rows.append(
                {
                    "prompt": prompt,
                    "response": f"{opener}{action}{closer}",
                    "valence": style["valence"],
                    "arousal": style["arousal"],
                    "label": label,
                }
            )
    return rows


def main() -> None:
    rows = build_rows()
    random.Random(42).shuffle(rows)
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    counts = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    print(f"dataset,{DEFAULT_OUTPUT}")
    print(f"rows,{len(rows)}")
    print(f"label_counts,{json.dumps(counts, ensure_ascii=False, sort_keys=True)}")


if __name__ == "__main__":
    main()
