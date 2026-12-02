"""Conversation details for the dashboard tests, including hostile text."""


def details():
    return {
        7: {
            "conversation_id": 7,
            "record_id": "r1",
            "demo_pairing": True,
            "pairs": [
                {"premise": "I never left", "hypothesis": "I lived in Paris", "score": 0.97},
                {"premise": "<script>alert('x')</script>", "hypothesis": "I lived in Paris", "score": 0.1},
            ],
        }
    }
