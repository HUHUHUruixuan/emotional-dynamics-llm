from emotional_dynamics_llm.encoder import RuleEmotionEncoder


def test_positive_text_has_positive_valence():
    encoder = RuleEmotionEncoder()

    emotion = encoder.encode("I feel happy and hopeful!")

    assert emotion.valence > 0.0
    assert emotion.arousal > 0.0


def test_negative_chinese_text_has_negative_valence_and_high_arousal():
    encoder = RuleEmotionEncoder()

    emotion = encoder.encode("我很焦虑，马上要崩溃了！")

    assert emotion.valence < 0.0
    assert emotion.arousal > 0.0


def test_calm_text_reduces_arousal():
    encoder = RuleEmotionEncoder()

    emotion = encoder.encode("慢慢来，保持冷静和平静")

    assert emotion.arousal < 0.0
