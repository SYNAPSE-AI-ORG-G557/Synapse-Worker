# Synapse-Worker/test_integration_nlu_intent.py
"""
Intent-only integration tester for RealNLUService.

Place this file alongside your repo, run from project root.
It expects src/ on PYTHONPATH (it adjusts sys.path) and a valid checkpoint.
Set NLU_CKPT env var to point to your .zip / folder / .pt package if needed.
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# allow locating src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

# Import RealMLService (robust import like your repo)
try:
    from services.real.real_ml import RealMLService
except Exception:
    try:
        from services.real.realml import RealMLService
    except Exception as exc:
        raise ImportError("Could not import RealMLService. Ensure src/services/real/real_ml.py or realml.py exists.") from exc

# Import RealNLUService
try:
    from services.real.nlu_service import RealNLUService
except Exception as exc:
    raise ImportError("Could not import RealNLUService from src/services/real/nlu_service.py") from exc


# Map small scenario categories (human-friendly) -> model meta-intent labels
SCENARIO_TO_META = {
    "set_alarm": "execute_task",
    "find_info": "retrieve_info",
    "store_note": "store_info",
    "book_flight": "execute_task",
    "play_music": "execute_task",
    "cancel_alarm": "flow_control",
    "thanks": "conversational",
    "greeting": "conversational",
    "credit_status": "finance_account",
    "report_lost_card": "finance_account",
    "weather": "retrieve_info",
    "calendar_query": "retrieve_info",
    "add_calendar": "store_info",
    "todo_add": "store_info",
    "repeat_cmd": "flow_control",
    "next_song": "execute_task",
    "what_song": "retrieve_info",
    "restaurant_reco": "general_question",
    "recipe": "general_question",
    "qa_factoid": "retrieve_info",
    "lists_query": "retrieve_info",
    "transport_ticket": "execute_task",
    "translate": "execute_task",
    "find_phone": "execute_task",
    "pay_bill": "execute_task",
    "balance": "finance_account",
    "news_query": "retrieve_info",
    "alarm_remove": "flow_control",
    "update_playlist": "execute_task",
    "who_made_you": "conversational",
}

# Basic tolerant intent match
def match_intent(predicted: Optional[str], expected_meta: str) -> bool:
    if not predicted:
        return False
    p = predicted.lower().strip()
    e = expected_meta.lower().strip()
    if p == e:
        return True
    # allow small variants (underscore/space)
    if p.replace("_", " ") == e.replace("_", " "):
        return True
    # allow if predicted contains expected token
    if e in p or p in e:
        return True
    return False


async def main():
    print("🔎 Intent-only integration test (RealNLUService)\n")

    default_ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "services", "real", "best_ckpt.pt"))
    checkpoint_path = os.environ.get("NLU_CKPT") or default_ckpt
    print(f"Using checkpoint path: {checkpoint_path}\n")

    if not Path(checkpoint_path).exists():
        print(f"❌ Checkpoint not found at {checkpoint_path}. Set NLU_CKPT or place checkpoint at default path.")
        raise SystemExit(2)

    # instantiate orchestrator and NLU (we inject NLU into service)
    service = RealMLService(device="cpu", use_api=False, api_key=None)
    try:
        real_nlu = RealNLUService(checkpoint_path=checkpoint_path, model_name="roberta-base", device="cpu")
    except Exception as e:
        print(f"❌ Failed to initialize RealNLUService: {e}")
        raise
    service.nlu_service = real_nlu
    print("✅ RealNLUService initialized and injected into RealMLService.\n")

    # 30+ test utterances mapped to scenario keys defined in SCENARIO_TO_META
    TEST_EXAMPLES = [
        ("Set an alarm for 7 AM tomorrow.", "set_alarm"),
        ("Wake me up at 6:30 on Monday.", "set_alarm"),
        ("Remind me to call mom at 5pm.", "set_alarm"),
        ("Add 'buy milk' to my grocery list.", "todo_add"),
        ("Put watering the plants on my to do list.", "todo_add"),
        ("What's the status of my credit card application?", "credit_status"),
        ("Report my Visa card lost immediately.", "report_lost_card"),
        ("How much is my current balance?", "balance"),
        ("Book a flight to Bangalore on June 10.", "book_flight"),
        ("Find me a cheap ticket to New York.", "book_flight"),
        ("Play some upbeat pop music.", "play_music"),
        ("Next song please.", "next_song"),
        ("Stop and cancel my alarm.", "cancel_alarm"),
        ("Cancel my last alarm.", "alarm_remove"),
        ("What's the weather like in Mumbai tomorrow?", "weather"),
        ("What's on my calendar for Friday?", "calendar_query"),
        ("Add 'doctor appointment' to my calendar on Friday 3pm.", "add_calendar"),
        ("Translate 'good morning' to Spanish.", "translate"),
        ("Find my phone.", "find_phone"),
        ("Pay my electricity bill.", "pay_bill"),
        ("Show me the latest news on AI.", "news_query"),
        ("What's the capital of Brazil?", "qa_factoid"),
        ("Recommend a good Italian restaurant nearby.", "restaurant_reco"),
        ("How do I make scrambled eggs?", "recipe"),
        ("What song is playing?", "what_song"),
        ("Add 'call John' to notes.", "store_note"),
        ("Please update my playlist with this artist.", "update_playlist"),
        ("Get me a transport ticket to the airport.", "transport_ticket"),
        ("Who made you?", "who_made_you"),
        ("Thanks, that helped!", "thanks"),
    ]

    total = 0
    correct = 0
    per_category = {}

    for text, scenario in TEST_EXAMPLES:
        expected_meta = SCENARIO_TO_META.get(scenario)
        if expected_meta is None:
            print(f"⚠️ Scenario '{scenario}' not mapped to meta-intent; skipping.")
            continue

        print(f"Input: {text}")
        try:
            nlu_out = await service.determine_intent_and_entities(text)
        except Exception as e:
            print(f"❌ NLU call failed: {e}")
            raise

        # normalize predicted label from service
        pred_label = None
        pred_score = None
        if isinstance(nlu_out, dict):
            # legacy keys
            if "labels" in nlu_out:
                pred_label = nlu_out.get("labels")
                pred_score = nlu_out.get("scores")
            # new shape
            elif "intent" in nlu_out and isinstance(nlu_out["intent"], dict):
                pred_label = nlu_out["intent"].get("primary_intent")
                pred_score = nlu_out["intent"].get("confidence")

        pred_label = str(pred_label) if pred_label is not None else None

        matched = match_intent(pred_label, expected_meta)
        total += 1
        if matched:
            correct += 1

        cat_stats = per_category.setdefault(expected_meta, {"total": 0, "correct": 0})
        cat_stats["total"] += 1
        if matched:
            cat_stats["correct"] += 1

        print(f" → predicted: {pred_label} (score={pred_score}) | expected meta: {expected_meta} | matched: {matched}\n")

    accuracy = correct / total if total else 0.0
    print("===== SUMMARY =====")
    print(f"Total tested: {total}")
    print(f"Correct: {correct} → Accuracy: {accuracy:.2%}\n")
    for cat, s in per_category.items():
        acc = s["correct"] / s["total"] if s["total"] else 0.0
        print(f" - {cat}: {s['correct']}/{s['total']} -> {acc:.2%}")

    # threshold for CI
    REQUIRED_ACC = 0.70
    if accuracy < REQUIRED_ACC:
        print(f"\n❌ Intent accuracy {accuracy:.2%} < required {REQUIRED_ACC:.2%}. Failing.")
        raise SystemExit(3)

    print("\n✅ Intent-only integration test passed.\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Integration test failed: {exc}")
        raise
