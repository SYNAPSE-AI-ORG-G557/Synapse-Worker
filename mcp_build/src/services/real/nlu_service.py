# FILE: src/services/real/nlu_service.py

import asyncio
import json
import logging
import tempfile
import zipfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime

import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,  # ✅ ADD: Import for NER model
    BatchEncoding,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Set up a dedicated logger for the active learning loop.
data_collector_logger = logging.getLogger('data_collector')
data_collector_logger.setLevel(logging.INFO)
Path("/code/data").mkdir(exist_ok=True)
handler = logging.FileHandler('/code/data/dataset.jsonl')
handler.setFormatter(logging.Formatter('%(message)s'))
if not data_collector_logger.handlers:
    data_collector_logger.addHandler(handler)


class IntentOnlyModel(nn.Module):
    """Fallback intent-only wrapper using backbone + single head."""
    def __init__(self, model_name: str, num_intents: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = getattr(self.backbone.config, "hidden_size", 768)
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden_size, num_intents)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None) or outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        return self.intent_head(pooled)


class RealNLUService:
    """
    ✨ MODIFIED: NLU service now loads and orchestrates BOTH an intent
    classification model and a Named Entity Recognition (NER) model.
    The extracted entities are used to create smarter, more robust guardrails.
    """
    DEFAULT_INTENTS = {"store_information": 0, "retrieve_information": 1, "general_question": 2, "execute_task": 3, "flow_control": 4, "finance_account": 5}

    def __init__(
        self,
        # ✅ MODIFIED: Renamed for clarity and added entity model path
        intent_checkpoint_path: str,
        entity_checkpoint_path: str,
        model_name: str = "roberta-base",
        device: Optional[str] = None,
        use_fp16: bool = False,
        label_maps: Optional[Dict[str, int]] = None,
        keep_extracted: bool = False,
        multi_label_threshold: float = 0.5,
    ):
        logger.info("Initializing RealNLUService with Dual Model support")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        logger.info(f"Device: {self.device}")

        self.use_fp16 = use_fp16
        self._provided_label_maps = label_maps or {}
        self._keep_extracted = keep_extracted
        self.multi_label_threshold = multi_label_threshold
        self.is_multi_label = False

        # --- Intent Model Attributes ---
        self.intent_model_name = model_name
        self.intent_checkpoint_path = intent_checkpoint_path
        self.intent_model: Optional[nn.Module] = None
        self.intent_tokenizer: Optional[AutoTokenizer] = None
        self.intent2id: Dict[str, int] = dict(self.DEFAULT_INTENTS)
        self.id2intent: Dict[int, str] = {v: k for k, v in self.intent2id.items()}

        # --- ✅ NEW: Entity Model Attributes ---
        self.entity_checkpoint_path = entity_checkpoint_path
        self.entity_model: Optional[AutoModelForTokenClassification] = None
        self.entity_tokenizer: Optional[AutoTokenizer] = None

        # --- Load Both Models ---
        self._load_intent_pipeline()
        self._load_entity_pipeline() # ✅ NEW: Call loader for the NER model

        logger.info("✅ RealNLUService is ready with Intent and Entity models.")
        if self.is_multi_label:
            logger.info(f"Intent model is in Multi-label mode with threshold {self.multi_label_threshold}")

    def _load_intent_pipeline(self):
        """Loads the intent classification model and its tokenizer."""
        logger.info(f"--- Loading INTENT model from: {self.intent_checkpoint_path} ---")
        pkg_dir, cleanup = self._prepare_package(self.intent_checkpoint_path)
        try:
            # Note: _load_tokenizer_and_label_maps now correctly sets self.intent_tokenizer
            self._load_tokenizer_and_label_maps(pkg_dir)
            if not self._try_hf_seq_class(pkg_dir):
                if not self._try_load_from_weights_file(pkg_dir):
                    self._load_from_state_dict(pkg_dir)
        finally:
            if not self._keep_extracted:
                try: cleanup()
                except Exception: pass

    # ✅ NEW: A dedicated loader for the NER model.
    def _load_entity_pipeline(self):
        """Loads the NER model and its tokenizer from the specified path."""
        logger.info(f"--- Loading ENTITY model from: {self.entity_checkpoint_path} ---")
        if not self.entity_checkpoint_path or not Path(self.entity_checkpoint_path).exists():
            logger.warning("Entity checkpoint path not provided or not found. NER will be disabled.")
            return

        pkg_dir, cleanup = self._prepare_package(self.entity_checkpoint_path)
        try:
            candidates = self._find_candidate_dirs(pkg_dir)
            loaded = False
            for cand in candidates:
                try:
                    self.entity_tokenizer = AutoTokenizer.from_pretrained(cand, use_fast=True, local_files_only=True)
                    self.entity_model = AutoModelForTokenClassification.from_pretrained(cand, local_files_only=True)
                    logger.info(f"Loaded NER tokenizer and model from {cand}")
                    loaded = True
                    break
                except Exception as e:
                    logger.debug(f"Failed to load NER model from {cand}: {e}")
                    continue
            
            if loaded and self.entity_model:
                self.entity_model.to(self.device)
                if self.use_fp16 and self.device.type == 'cuda':
                    self.entity_model.half()
                self.entity_model.eval()
            else:
                logger.error("Could not load NER model from any candidate directory.")
                self.entity_model = None # Ensure it's None if loading fails
        finally:
            if not self._keep_extracted:
                try: cleanup()
                except Exception: pass

    def _prepare_package(self, path: str) -> Tuple[Optional[str], callable]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint path not found: {path}")

        if p.suffix.lower() == ".zip":
            tmp = tempfile.mkdtemp(prefix="nlu_pkg_")
            logger.info("Extracting zip to %s", tmp)
            with zipfile.ZipFile(str(p), "r") as z:
                z.extractall(tmp)
            return tmp, lambda: shutil.rmtree(tmp, ignore_errors=True)
        if p.is_dir():
            return str(p), lambda: None
        return None, lambda: None

    def _find_candidate_dirs(self, pkg_dir: Optional[str]) -> List[str]:
        candidates = []
        if pkg_dir:
            candidates.append(pkg_dir)
            p = Path(pkg_dir)
            # Prioritize checkpoints as they are more specific
            for sub in sorted(p.glob("**/checkpoint-*"), key=lambda x: str(x)):
                if sub.is_dir(): candidates.append(str(sub))
            # Fallback to any subdirectory
            for sub in sorted(p.iterdir()):
                if sub.is_dir(): candidates.append(str(sub))
        return candidates

    def _load_tokenizer_and_label_maps(self, pkg_dir: Optional[str]):
        # This function loads configs for the INTENT model.
        if self._provided_label_maps and isinstance(self._provided_label_maps, dict):
            if "intent2id" in self._provided_label_maps and isinstance(self._provided_label_maps["intent2id"], dict):
                self.intent2id = self._provided_label_maps["intent2id"]
                self.id2intent = {v: k for k, v in self.intent2id.items()}
                logger.info("Using explicit label maps from constructor.")
        
        if pkg_dir:
            # Try loading from a custom label_map.json first
            lm = Path(pkg_dir) / "label_map.json"
            if lm.exists():
                try:
                    data = json.loads(lm.read_text(encoding="utf-8"))
                    if isinstance(data.get("intent2id"), dict): self.intent2id = data["intent2id"]
                    elif isinstance(data, dict) and all(isinstance(v, int) for v in data.values()): self.intent2id = data
                    self.id2intent = {v: k for k, v in self.intent2id.items()}
                    logger.info("Loaded intent2id from label_map.json")
                except Exception as e:
                    logger.warning("Failed to parse label_map.json: %s", e)
            
            # Then try to infer from model's config.json
            for cand in self._find_candidate_dirs(pkg_dir):
                cfg_path = Path(cand) / "config.json"
                if cfg_path.exists():
                    try:
                        cfgj = json.loads(cfg_path.read_text(encoding="utf-8"))
                        if cfgj.get("problem_type") == "multi_label_classification": self.is_multi_label = True
                        
                        id2label = cfgj.get("id2label")
                        if isinstance(id2label, dict):
                            self.id2intent = {int(k): v for k, v in id2label.items()}
                            self.intent2id = {v: k for k, v in self.id2intent.items()}
                            logger.info("Loaded label mapping from config.json in %s", cand)
                            break
                    except Exception: continue

        # Load the tokenizer
        loaded = False
        if pkg_dir:
            for cand in self._find_candidate_dirs(pkg_dir):
                try:
                    self.intent_tokenizer = AutoTokenizer.from_pretrained(cand, use_fast=True, local_files_only=True)
                    logger.info("Loaded intent tokenizer from %s", cand)
                    loaded = True
                    break
                except Exception: continue
        
        if not loaded:
            try:
                self.intent_tokenizer = AutoTokenizer.from_pretrained(self.intent_model_name, use_fast=True)
                logger.info("Loaded intent tokenizer from model_name: %s", self.intent_model_name)
            except Exception as e:
                logger.error("Failed to load intent tokenizer from model_name: %s", e)
                raise

    def _try_hf_seq_class(self, pkg_dir: Optional[str]) -> bool:
        if not pkg_dir: return False
        for cand in self._find_candidate_dirs(pkg_dir):
            try:
                logger.info("Trying AutoModelForSequenceClassification.from_pretrained(%s)", cand)
                model = AutoModelForSequenceClassification.from_pretrained(cand, local_files_only=True)
                self.intent_model = model.to(self.device)
                if self.use_fp16 and self.device.type == "cuda": self.intent_model.half()
                self.intent_model.eval()
                logger.info("Loaded HF SequenceClassification model from %s", cand)
                return True
            except Exception as e:
                logger.debug("AutoModelForSequenceClassification load failed for %s: %s", cand, e)
                continue
        return False

    def _try_load_from_weights_file(self, pkg_dir: Optional[str]) -> bool:
        if not pkg_dir: return False
        p = Path(pkg_dir)
        candidates = sorted(p.glob("**/*model*.bin"), key=lambda f: f.stat().st_size, reverse=True)
        for f in candidates:
            parent = str(f.parent)
            try:
                logger.info("Attempting AutoModelForSequenceClassification from parent: %s", parent)
                model = AutoModelForSequenceClassification.from_pretrained(parent, local_files_only=True)
                self.intent_model = model.to(self.device)
                if self.use_fp16 and self.device.type == "cuda": self.intent_model.half()
                self.intent_model.eval()
                logger.info("Loaded HF model from weights parent %s", parent)
                return True
            except Exception as e:
                logger.debug("Failed loading from parent %s: %s", parent, e)
                continue
        return False

    def _load_from_state_dict(self, pkg_dir: Optional[str]):
        candidates = []
        if Path(self.intent_checkpoint_path).is_file() and Path(self.intent_checkpoint_path).suffix == ".pt":
            candidates.append(Path(self.intent_checkpoint_path))
        if pkg_dir:
            candidates.extend(list(Path(pkg_dir).glob("**/*.pt")))
        if not candidates:
            raise FileNotFoundError("No .pt checkpoints found for fallback loading.")

        # Heuristic to find the best .pt file
        candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        chosen = candidates[0]
        logger.info("Loading state_dict fallback from %s", chosen)
        ck = torch.load(str(chosen), map_location="cpu")
        
        # Infer labels from checkpoint if available
        if isinstance(ck, dict):
            if isinstance(ck.get("intent2id"), dict): self.intent2id = ck["intent2id"]
            self.id2intent = {v: k for k, v in self.intent2id.items()}

        num_intents = len(self.intent2id)
        self.intent_model = IntentOnlyModel(model_name=self.intent_model_name, num_intents=num_intents)
        state_dict = ck.get("model_state_dict", ck)

        # Clean state_dict keys
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}

        try:
            self.intent_model.load_state_dict(cleaned, strict=False)
            logger.info("Loaded intent state_dict with strict=False")
        except Exception as e:
            logger.error("All attempts to load intent state_dict failed: %s", e)
            raise

        self.intent_model.to(self.device)
        if self.use_fp16 and self.device.type == "cuda": self.intent_model.half()
        self.intent_model.eval()
        logger.info("Fallback intent state-dict model ready.")

    async def process_text(self, text: str) -> Dict[str, Any]:
        """Runs intent classification on the given text."""
        return await asyncio.to_thread(self._run_intent, text)

    def _run_intent(self, text: str) -> Dict[str, Any]:
        if not self.intent_model or not self.intent_tokenizer:
            return {"intent": {"labels": ["unknown"], "scores": [0.0], "all_intents": {}}}

        encoding = self.intent_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            out = self.intent_model(**inputs)
            logits = getattr(out, "logits", out)
            
            if self.is_multi_label:
                probs = torch.sigmoid(logits)
                preds = (probs[0] > self.multi_label_threshold).nonzero().squeeze()
                if preds.numel() == 0: preds = torch.argmax(logits, dim=-1)
                pred_ids = preds.tolist() if preds.numel() > 1 else [preds.item()]
                labels = [self.id2intent.get(pid) for pid in pred_ids]
                scores = [probs[0, pid].item() for pid in pred_ids]
                all_intents = {self.id2intent.get(i): p.item() for i, p in enumerate(probs[0])}
            else:
                probs = torch.softmax(logits, dim=-1)
                pred_id = torch.argmax(logits, dim=-1).item()
                labels = [self.id2intent.get(pred_id)]
                scores = [probs[0, pred_id].item()]
                all_intents = {self.id2intent.get(i): p.item() for i, p in enumerate(probs[0])}

        return {"intent": {"labels": labels, "scores": scores, "all_intents": all_intents}}
    
    # ✅ NEW: A dedicated function to run NER inference and aggregate results.
    def _run_ner(self, text: str) -> List[Dict[str, Any]]:
        """✅ CORRECTED: Performs NER, properly aggregating subword tokens."""
        if self.entity_model is None or self.entity_tokenizer is None:
            return []

        inputs = self.entity_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        input_ids = inputs["input_ids"].to(self.device)

        with torch.no_grad():
            logits = self.entity_model(input_ids).logits

        predictions = torch.argmax(logits, dim=2)[0]
        tokens = self.entity_tokenizer.convert_ids_to_tokens(input_ids[0])
        id2label = self.entity_model.config.id2label

        entities = []
        current_entity_tokens = []
        current_entity_label = None

        for token, pred_id in zip(tokens, predictions.cpu().numpy()):
            if token in (self.entity_tokenizer.cls_token, self.entity_tokenizer.sep_token, self.entity_tokenizer.pad_token):
                continue
            
            label = id2label[pred_id]
            
            if label.startswith("B-"):
                # If we were in the middle of another entity, save it first
                if current_entity_tokens:
                    entity_text = self.entity_tokenizer.convert_tokens_to_string(current_entity_tokens)
                    entities.append({"text": entity_text, "label": current_entity_label})
                
                # Start a new entity
                current_entity_tokens = [token]
                current_entity_label = label[2:]
            elif label.startswith("I-") and current_entity_label == label[2:]:
                # Continue the current entity
                current_entity_tokens.append(token)
            else:
                # Not in an entity, so save the previous one if it exists
                if current_entity_tokens:
                    entity_text = self.entity_tokenizer.convert_tokens_to_string(current_entity_tokens)
                    entities.append({"text": entity_text, "label": current_entity_label})
                current_entity_tokens = []
                current_entity_label = None
        
        # Add the last entity if the text ends with one
        if current_entity_tokens:
            entity_text = self.entity_tokenizer.convert_tokens_to_string(current_entity_tokens)
            entities.append({"text": entity_text, "label": current_entity_label})

        return entities

    def _aggregate_entity(self, entity_tokens: List[Tuple[str, int]], id2label: Dict[int, str]) -> Dict[str, Any]:
        """Helper to form a single entity from a list of B- and I- tokens."""
        text = self.entity_tokenizer.convert_tokens_to_string([t[0] for t in entity_tokens])
        label = id2label[entity_tokens[0][1]][2:] # Get type from B- tag
        return {"text": text, "label": label}

    # ✨ MODIFIED: The main public method is now fully upgraded with NER-powered guardrails.
    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        """
        Processes text to determine intent and entities, applies robust entity-based
        guardrails, and logs the result for active learning.
        """
        # Step 1 & 2: Run both models in parallel
        intent_task = self.process_text(text)
        ner_task = asyncio.to_thread(self._run_ner, text)
        intent_res, extracted_entities = await asyncio.gather(intent_task, ner_task)
        
        intent_data = intent_res["intent"]
        
        # Prepare for guardrails
        model_predicted_intent = intent_data.get("labels", ["unknown"])[0]
        final_intent = model_predicted_intent
        guardrail_triggered = False
        original_text_lower = text.lower()
        entity_labels = {entity['label'] for entity in extracted_entities}

        # --- Keyword Guardrails (First line of defense) ---
        strong_store_info_keywords = ["my name is", "remember that", "make a note", "log that"]
        if any(keyword in original_text_lower for keyword in strong_store_info_keywords):
            if final_intent != 'store_information':
                logger.warning(f"GUARDRAIL: Overriding '{final_intent}' to 'store_information' for keyword.")
                final_intent, guardrail_triggered = 'store_information', True

        # --- ✅ NEW: Powerful Entity-Based Guardrails ---
        if not guardrail_triggered:
            # Rule 1: Scheduling entities imply an action, not just storing info.
            if final_intent == 'store_information' and ('DATE' in entity_labels or 'TIME' in entity_labels):
                logger.warning(f"GUARDRAIL: Overriding '{final_intent}' to 'execute_task' due to scheduling entities.")
                final_intent, guardrail_triggered = 'execute_task', True
            
            # Rule 2: Specific entities suggest retrieving targeted info, not a general question.
            elif final_intent == 'general_question' and ('PERSON' in entity_labels or 'ORGANIZATION' in entity_labels):
                logger.warning(f"GUARDRAIL: Overriding '{final_intent}' to 'retrieve_information' due to specific entities.")
                final_intent, guardrail_triggered = 'retrieve_information', True
            
            # Rule 3: Monetary values suggest a specific task, not a general question.
            elif final_intent == 'general_question' and 'MONEY' in entity_labels:
                logger.warning(f"GUARDRAIL: Overriding '{final_intent}' to 'execute_task' due to monetary entity.")
                final_intent, guardrail_triggered = 'execute_task', True

        # --- Logging for Active Learning ---
        top_score = max(intent_data.get("scores", [0.0]))
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "text": text,
            "model_prediction": model_predicted_intent,
            "final_intent_or_ground_truth": final_intent,
            "confidence": top_score,
            "guardrail_triggered": guardrail_triggered,
            "extracted_entities": extracted_entities
        }
        data_collector_logger.info(json.dumps(log_entry))

        return {
            "labels": [final_intent],
            "scores": [top_score], # Return as list for consistency
            "entities": extracted_entities
        }