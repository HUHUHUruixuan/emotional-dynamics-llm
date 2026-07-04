from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SEP = "<sep>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK, SEP]


@dataclass(frozen=True)
class EmotionTextSample:
    user_text: str
    target_text: str
    emotion: tuple[float, float]
    quadrant: str


@dataclass(frozen=True)
class EmotionTextBatch:
    input_ids: Tensor
    target_ids: Tensor
    emotion: Tensor


class CharTokenizer:
    def __init__(self, texts: list[str]) -> None:
        chars = sorted({char for text in texts for char in text})
        self.tokens = SPECIAL_TOKENS + [char for char in chars if char not in SPECIAL_TOKENS]
        self.token_to_id = {token: idx for idx, token in enumerate(self.tokens)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        self.pad_id = self.token_to_id[PAD]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.unk_id = self.token_to_id[UNK]
        self.sep_id = self.token_to_id[SEP]

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.token_to_id.get(char, self.unk_id) for char in text]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int] | Tensor) -> str:
        if isinstance(ids, Tensor):
            ids = ids.detach().cpu().tolist()
        chars: list[str] = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), UNK)
            if token in {PAD, BOS}:
                continue
            if token == EOS:
                break
            if token == SEP:
                chars.append(" ")
            elif token != UNK:
                chars.append(token)
        return "".join(chars)


def build_phase4_samples() -> list[EmotionTextSample]:
    seeds = [
        "我今天没有完成计划。",
        "我刚刚通过考试了。",
        "项目遇到了一点问题。",
        "今天发生了一件事。",
        "我准备开始新的任务。",
        "我和朋友聊了一会儿。",
    ]
    styles = [
        ((0.85, 0.75), "positive_high", "太好了！这很值得开心，继续保持这股劲头！"),
        ((-0.80, 0.75), "negative_high", "这确实让人着急，先把最麻烦的地方拆开处理。"),
        ((-0.75, -0.70), "negative_low", "听起来有些低落，先让自己缓一缓也没关系。"),
        ((0.75, -0.65), "positive_low", "没关系，慢慢来，保持平静就已经很好了。"),
    ]
    samples: list[EmotionTextSample] = []
    for user_text in seeds:
        for emotion, quadrant, target in styles:
            samples.append(
                EmotionTextSample(
                    user_text=user_text,
                    target_text=target,
                    emotion=emotion,
                    quadrant=quadrant,
                )
            )
    return samples


def collate_emotion_text_batch(
    samples: list[EmotionTextSample],
    tokenizer: CharTokenizer,
    max_length: int = 96,
    device: torch.device | str = "cpu",
) -> EmotionTextBatch:
    if not samples:
        raise ValueError("samples must not be empty.")
    device = torch.device(device)
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    emotions: list[tuple[float, float]] = []

    for sample in samples:
        sequence = f"用户：{sample.user_text} 助手：{sample.target_text}"
        ids = tokenizer.encode(sequence, add_bos=True, add_eos=True)[:max_length]
        if len(ids) < 2:
            raise ValueError("encoded sequence is too short.")
        input_ids = ids[:-1]
        target_ids = ids[1:]
        input_rows.append(input_ids)
        target_rows.append(target_ids)
        emotions.append(sample.emotion)

    width = max(len(row) for row in input_rows)
    input_tensor = torch.full((len(samples), width), tokenizer.pad_id, dtype=torch.long, device=device)
    target_tensor = torch.full((len(samples), width), tokenizer.pad_id, dtype=torch.long, device=device)
    for idx, (input_ids, target_ids) in enumerate(zip(input_rows, target_rows)):
        input_tensor[idx, : len(input_ids)] = torch.tensor(input_ids, dtype=torch.long, device=device)
        target_tensor[idx, : len(target_ids)] = torch.tensor(target_ids, dtype=torch.long, device=device)

    return EmotionTextBatch(
        input_ids=input_tensor,
        target_ids=target_tensor,
        emotion=torch.tensor(emotions, dtype=torch.float32, device=device),
    )
