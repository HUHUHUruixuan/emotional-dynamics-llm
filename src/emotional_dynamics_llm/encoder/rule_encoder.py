from __future__ import annotations

import re

from emotional_dynamics_llm.types import EmotionVector


class RuleEmotionEncoder:
    def __init__(self) -> None:
        self.positive_words = {
            "good",
            "great",
            "happy",
            "hope",
            "love",
            "thanks",
            "win",
            "calm",
            "开心",
            "高兴",
            "喜欢",
            "感谢",
            "希望",
            "顺利",
            "舒服",
        }
        self.negative_words = {
            "bad",
            "sad",
            "angry",
            "fear",
            "hate",
            "hurt",
            "lose",
            "worry",
            "难过",
            "生气",
            "焦虑",
            "害怕",
            "讨厌",
            "痛苦",
            "失败",
            "担心",
        }
        self.arousal_words = {
            "urgent",
            "excited",
            "angry",
            "panic",
            "fast",
            "now",
            "紧急",
            "激动",
            "愤怒",
            "崩溃",
            "立刻",
            "马上",
            "太",
        }
        self.calm_words = {
            "calm",
            "quiet",
            "relax",
            "slow",
            "peace",
            "冷静",
            "平静",
            "放松",
            "慢慢",
            "安心",
        }

    def encode(self, text: str) -> EmotionVector:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        tokens = self._tokens(text)
        if not tokens:
            return EmotionVector(0.0, 0.0)

        positive = self._count_matches(tokens, self.positive_words)
        negative = self._count_matches(tokens, self.negative_words)
        arousal = self._count_matches(tokens, self.arousal_words)
        calm = self._count_matches(tokens, self.calm_words)
        punctuation_boost = min(text.count("!") + text.count("！"), 3)

        valence = self._clip((positive - negative) / max(1.0, positive + negative + 1.0))
        arousal_value = self._clip(
            (arousal + punctuation_boost - calm) / max(1.0, arousal + calm + punctuation_boost + 1.0)
        )
        return EmotionVector(valence=valence, arousal=arousal_value)

    def _tokens(self, text: str) -> list[str]:
        lowered = text.lower()
        latin_tokens = re.findall(r"[a-z]+", lowered)
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
        cjk_words = [word for word in self._all_cjk_words() if word in text]
        return latin_tokens + cjk_chars + cjk_words

    def _all_cjk_words(self) -> set[str]:
        return {
            word
            for word_set in (
                self.positive_words,
                self.negative_words,
                self.arousal_words,
                self.calm_words,
            )
            for word in word_set
            if any("\u4e00" <= char <= "\u9fff" for char in word)
        }

    @staticmethod
    def _count_matches(tokens: list[str], words: set[str]) -> int:
        return sum(1 for token in tokens if token in words)

    @staticmethod
    def _clip(value: float) -> float:
        return max(-1.0, min(1.0, float(value)))
