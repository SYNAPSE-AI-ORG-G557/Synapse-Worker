# src/services/real/nlu_service.py
import asyncio
import json
import logging
import tempfile
import zipfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BatchEncoding,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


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
    Zip/dir-aware intent-only NLU loader.

    Behavior summary:
      - If checkpoint_path is .zip -> extract into temp dir and search inside.
      - Try in order:
          1) AutoModelForSequenceClassification.from_pretrained(package_dir)
          2) Find best .safetensors / pytorch_model.bin / *.bin and use from_pretrained on parent dir
          3) Find largest .pt state_dict inside package and load into IntentOnlyModel (strict then strict=False)
      - Tokenizer: try to load from package dir (common subfolders like 'checkpoint-*'), fallback to model_name.
      - Label maps: prefer explicit label_map.json, then model.config.id2label, then intent2id inside .pt checkpoint, else fallback to sensible defaults.
      - Returns minimal intent-only outputs (no entities/sentiment).
    """

    DEFAULT_INTENTS = {
        "store_information": 0,
        "retrieve_information": 1,
        "general_question": 2,
        "execute_task": 3,
        "flow_control": 4,
        "finance_account": 5,
    }

    def __init__(
        self,
        checkpoint_path: str,
        model_name: str = "roberta-base",
        device: Optional[str] = None,
        use_fp16: bool = False,
        label_maps: Optional[Dict[str, int]] = None,
        keep_extracted: bool = False,
        # 🔹 New parameter for multi-label threshold
        multi_label_threshold: float = 0.5,
    ):
        logger.info("Initializing RealNLUService")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        logger.info(f"Device: {self.device}")

        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self._provided_label_maps = label_maps or {}
        self._keep_extracted = keep_extracted
        # 🔹 Store threshold and multi-label flag
        self.multi_label_threshold = multi_label_threshold
        self.is_multi_label = False

        # intent maps (may be overwritten)
        self.intent2id: Dict[str, int] = dict(self.DEFAULT_INTENTS)
        self.id2intent: Dict[int, str] = {v: k for k, v in self.intent2id.items()}

        # placeholders
        self.tokenizer = None
        self.model = None
        self._pkg_dir = None
        self._cleanup_fn = lambda: None

        # prepare package
        pkg_dir, cleanup = self._prepare_package(self.checkpoint_path)
        self._pkg_dir = pkg_dir
        self._cleanup_fn = cleanup

        try:
            # resolve tokenizer and label maps first
            self._load_tokenizer_and_label_maps(pkg_dir)

            # try HF sequence-classification load (preferred)
            if not self._try_hf_seq_class(pkg_dir):
                # try to detect HF weights file inside pkg and load
                if not self._try_load_from_weights_file(pkg_dir):
                    # final fallback: load .pt state_dict into IntentOnlyModel
                    self._load_from_state_dict(pkg_dir)
        finally:
            if not self._keep_extracted:
                try:
                    cleanup()
                except Exception:
                    pass

        logger.info("RealNLUService ready. Intents: %s", list(self.intent2id.keys()))
        if self.is_multi_label:
            logger.info(f"Multi-label mode enabled with threshold {self.multi_label_threshold}")

    # -------------------- package utilities --------------------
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
        # single file (may be .pt). return None but cleanup no-op
        return None, lambda: None

    def _find_candidate_dirs(self, pkg_dir: Optional[str]) -> List[str]:
        """Return list of candidate directories to try (pkg_dir, pkg_dir/checkpoint-*, nested folders)."""
        candidates = []
        if pkg_dir:
            candidates.append(pkg_dir)
            p = Path(pkg_dir)
            # common HF trainer checkpoint layout: checkpoint-1234/... and top-level subdirs with configs
            for sub in sorted(p.glob("**/checkpoint-*"), key=lambda x: str(x)):
                if sub.is_dir():
                    candidates.append(str(sub))
            # also consider immediate subdirs that may hold model files
            for sub in sorted(p.iterdir()):
                if sub.is_dir():
                    candidates.append(str(sub))
        return candidates

    # -------------------- tokenizer & label maps --------------------
    def _load_tokenizer_and_label_maps(self, pkg_dir: Optional[str]):
        # 1) explicit label map passed in
        if self._provided_label_maps and isinstance(self._provided_label_maps, dict):
            if "intent2id" in self._provided_label_maps and isinstance(self._provided_label_maps["intent2id"], dict):
                self.intent2id = self._provided_label_maps["intent2id"]
                self.id2intent = {v: k for k, v in self.intent2id.items()}
                logger.info("Using explicit label maps from constructor.")
        # 2) try package label_map.json
        if pkg_dir:
            lm = Path(pkg_dir) / "label_map.json"
            if lm.exists():
                try:
                    data = json.loads(lm.read_text(encoding="utf-8"))
                    if isinstance(data.get("intent2id"), dict):
                        self.intent2id = data["intent2id"]
                    elif isinstance(data, dict) and all(isinstance(v, int) for v in data.values()):
                        self.intent2id = data
                    self.id2intent = {v: k for k, v in self.intent2id.items()}
                    logger.info("Loaded intent2id from label_map.json")
                except Exception as e:
                    logger.warning("Failed to parse label_map.json: %s", e)

        # 3) try config.json id2label in candidate dirs
        if pkg_dir:
            for cand in self._find_candidate_dirs(pkg_dir):
                cfg = Path(cand) / "config.json"
                if cfg.exists():
                    try:
                        cfgj = json.loads(cfg.read_text(encoding="utf-8"))
                        # 🔹 Check for multi-label problem type
                        if cfgj.get("problem_type") == "multi_label_classification":
                            self.is_multi_label = True
                        id2label = cfgj.get("id2label") or cfgj.get("label2id") or cfgj.get("label_map")
                        if isinstance(id2label, dict):
                            # normalize: id2label may be { "0": "LABEL" } or { "LABEL": 0 }
                            if all(isinstance(k, str) and k.isdigit() for k in id2label.keys()):
                                self.id2intent = {int(k): v for k, v in id2label.items()}
                                self.intent2id = {v: k for k, v in self.id2intent.items()}
                            elif all(isinstance(v, int) for v in id2label.values()):
                                self.intent2id = id2label
                                self.id2intent = {v: k for k, v in self.intent2id.items()}
                            logger.info("Loaded label mapping from config.json in %s", cand)
                            break
                    except Exception:
                        continue

        # 4) load tokenizer: try candidate dirs first, fallback to model_name
        loaded = False
        if pkg_dir:
            for cand in self._find_candidate_dirs(pkg_dir):
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(cand, use_fast=True, local_files_only=True)
                    logger.info("Loaded tokenizer from %s", cand)
                    loaded = True
                    break
                except Exception:
                    continue
        if not loaded:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
                logger.info("Loaded tokenizer from model_name: %s", self.model_name)
            except Exception as e:
                logger.error("Failed to load tokenizer from model_name: %s", e)
                raise

    # -------------------- HF sequence classification --------------------
    def _try_hf_seq_class(self, pkg_dir: Optional[str]) -> bool:
        if not pkg_dir:
            return False
        # try candidate dirs
        for cand in self._find_candidate_dirs(pkg_dir):
            try:
                logger.info("Trying AutoModelForSequenceClassification.from_pretrained(%s)", cand)
                model = AutoModelForSequenceClassification.from_pretrained(cand, local_files_only=True)
                # if id2label exists in config, adopt it
                cfg = getattr(model, "config", None)
                if cfg:
                    # 🔹 Check for multi-label problem type in the model's config
                    if getattr(cfg, "problem_type", None) == "multi_label_classification":
                        self.is_multi_label = True
                    if getattr(cfg, "id2label", None):
                        try:
                            self.id2intent = {int(k): v for k, v in cfg.id2label.items()}
                            self.intent2id = {v: k for k, v in self.id2intent.items()}
                            logger.info("Loaded id2label from model config.")
                        except Exception:
                            pass
                self.model = model.to(self.device)
                if self.use_fp16 and self.device.type == "cuda":
                    self.model.half()
                self.model.eval()
                logger.info("Loaded HF SequenceClassification model from %s", cand)
                return True
            except Exception as e:
                logger.debug("AutoModelForSequenceClassification load failed for %s: %s", cand, e)
                continue
        return False

    # -------------------- try loading typical HF weight files --------------------
    def _try_load_from_weights_file(self, pkg_dir: Optional[str]) -> bool:
        """
        Search for weight files like 'pytorch_model.bin' or 'model.safetensors' and try from_pretrained on parent dir.
        """
        if not pkg_dir:
            return False
        p = Path(pkg_dir)
        weight_names = ["pytorch_model.bin", "model.safetensors", "pytorch_model-*.bin", "*.safetensors"]
        # flatten search for likely files
        candidates = []
        for pattern in ["**/pytorch_model.bin", "**/model.safetensors", "**/pytorch_model-*.bin", "**/*.safetensors", "**/*.bin"]:
            for f in p.glob(pattern):
                if f.is_file():
                    candidates.append(f)
        # sort by size (biggest first)
        candidates = sorted(candidates, key=lambda x: x.stat().st_size if x.exists() else 0, reverse=True)
        for f in candidates:
            parent = str(f.parent)
            try:
                logger.info("Attempting AutoModelForSequenceClassification.from_pretrained on parent: %s (weights: %s)", parent, f.name)
                model = AutoModelForSequenceClassification.from_pretrained(parent, local_files_only=True)
                self.model = model.to(self.device)
                cfg = getattr(model, "config", None)
                if cfg:
                    # 🔹 Check for multi-label problem type
                    if getattr(cfg, "problem_type", None) == "multi_label_classification":
                        self.is_multi_label = True
                    if getattr(cfg, "id2label", None):
                        try:
                            self.id2intent = {int(k): v for k, v in cfg.id2label.items()}
                            self.intent2id = {v: k for k, v in self.id2intent.items()}
                            logger.info("Loaded id2label from model config.")
                        except Exception:
                            pass
                if self.use_fp16 and self.device.type == "cuda":
                    self.model.half()
                self.model.eval()
                logger.info("Loaded HF model from weights parent %s", parent)
                return True
            except Exception as e:
                logger.debug("Failed loading from parent %s (%s): %s", parent, f.name, e)
                continue
        return False

    # -------------------- fallback: load .pt state_dict --------------------
    def _load_from_state_dict(self, pkg_dir: Optional[str]):
        # candidate .pt files: prefer 'best' or largest non-scaler
        candidates = []
        if Path(self.checkpoint_path).is_file() and Path(self.checkpoint_path).suffix == ".pt":
            candidates.append(Path(self.checkpoint_path))
        if pkg_dir:
            candidates = list(Path(pkg_dir).glob("**/*.pt")) + candidates
        if not candidates:
            raise FileNotFoundError("No .pt checkpoints found in package for fallback loading.")

        # prefer non-scaler and largest file
        def score(p: Path):
            s = p.stat().st_size
            name = p.name.lower()
            penalty = 0
            if "scaler" in name or "optimizer" in name or "scheduler" in name:
                penalty += 10**9
            if "best" in name:
                s += 2**30
            return s - penalty

        candidates = sorted(candidates, key=score, reverse=True)
        chosen = candidates[0]
        logger.info("Loading state_dict fallback from %s", chosen)
        ck = torch.load(str(chosen), map_location="cpu")

        # try to extract intent mapping if present
        if isinstance(ck, dict):
            if isinstance(ck.get("intent2id"), dict):
                self.intent2id = ck.get("intent2id")
            elif "intent_labels" in ck and isinstance(ck["intent_labels"], (list, tuple)):
                self.intent2id = {lbl: i for i, lbl in enumerate(ck["intent_labels"])}
            self.id2intent = {v: k for k, v in self.intent2id.items()}

        num_intents = len(self.intent2id) or len(self.DEFAULT_INTENTS)
        # instantiate fallback model
        self.model = IntentOnlyModel(model_name=self.model_name, num_intents=num_intents)
        # extract plausible state_dict
        state_dict = ck.get("model_state_dict", ck)
        # common wrappers detection
        if isinstance(state_dict, dict) and not any(isinstance(v, torch.Tensor) for v in state_dict.values()):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in ck and isinstance(ck[key], dict):
                    state_dict = ck[key]
                    break

        # clean keys
        cleaned = {}
        if isinstance(state_dict, dict):
            for k, v in state_dict.items():
                newk = k.replace("module.", "")
                # try to normalize prefixes commonly seen:
                newk = newk.replace("roberta.", "backbone.")
                newk = newk.replace("encoder.", "backbone.encoder.")
                cleaned[newk] = v
        else:
            raise RuntimeError("Checkpoint does not contain a valid state_dict.")

        # try strict load then fallback to some prefixed variants
        try:
            self.model.load_state_dict(cleaned)
            logger.info("Loaded state_dict with strict=True")
        except Exception as e:
            logger.warning("Strict load failed: %s. Trying strict=False and a couple of key-mapping heuristics.", e)
            try:
                self.model.load_state_dict(cleaned, strict=False)
                logger.info("Loaded state_dict with strict=False")
            except Exception as e2:
                # attempt key-prefix swaps: backbone.<->roberta.
                remapped = {}
                for k, v in cleaned.items():
                    if k.startswith("backbone."):
                        remapped[k.replace("backbone.", "roberta.")] = v
                    elif k.startswith("roberta."):
                        remapped[k.replace("roberta.", "backbone.")] = v
                    else:
                        remapped[k] = v
                try:
                    self.model.load_state_dict(remapped, strict=False)
                    logger.info("Loaded remapped state_dict with strict=False")
                except Exception as e3:
                    logger.error("All attempts to load state_dict failed: %s", e3)
                    raise

        self.model.to(self.device)
        if self.use_fp16 and self.device.type == "cuda":
            self.model.half()
        self.model.eval()
        logger.info("Fallback state-dict model ready.")

    # -------------------- inference --------------------
    async def process_text(self, text: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._run_intent, text)

    def _run_intent(self, text: str) -> Dict[str, Any]:
        if self.tokenizer is None:
            self._load_tokenizer_and_label_maps(self._pkg_dir)
        encoding: BatchEncoding = self.tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in encoding.items() if k in ("input_ids", "attention_mask")}
        
        with torch.no_grad():
            out = self.model(**inputs)
            logits = getattr(out, "logits", out)
            
            # 🔹 DYNAMICALLY handle single vs multi-label
            if self.is_multi_label:
                # Multi-label: Use sigmoid and a threshold
                probs = torch.sigmoid(logits)
                predictions = probs[0] > self.multi_label_threshold
                pred_ids_tensor = predictions.nonzero(as_tuple=False).squeeze(-1)
                
                # Fallback to the single best prediction if none are above the threshold
                if pred_ids_tensor.numel() == 0:
                    pred_ids_tensor = torch.argmax(logits, dim=-1)

                pred_ids = pred_ids_tensor.tolist()
                if not isinstance(pred_ids, list): # Ensure it's a list
                    pred_ids = [pred_ids]

                labels = [self.id2intent.get(pid, str(pid)) for pid in pred_ids]
                scores = [probs[0, pid].item() for pid in pred_ids]
                all_intents = {self.id2intent.get(i, str(i)): p.item() for i, p in enumerate(probs[0])}

            else:
                # Single-label: Use softmax and argmax
                probs = torch.softmax(logits, dim=-1)
                pred_id = int(torch.argmax(logits, dim=-1).item())
                confidence = float(probs[0, pred_id].item())
                label = self.id2intent.get(pred_id, str(pred_id))
                
                # Unify the output structure
                labels = [label]
                scores = [confidence]
                all_intents = {self.id2intent.get(i, str(i)): float(probs[0, i].item()) for i in range(logits.size(-1))}

        # Return a unified structure with lists for labels and scores
        return {"intent": {"labels": labels, "scores": scores, "all_intents": all_intents}}

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        """Compatibility wrapper that processes raw labels for multi-intent output."""
        res = await self.process_text(text)
        intent_data = res["intent"]
        
        raw_labels = intent_data.get("labels", [])
        scores = intent_data.get("scores", [])
        
        # 🔹 Process labels that may contain "||"
        final_labels = set()
        for label in raw_labels:
            final_labels.update(label.split('||'))
            
        # For the simplified 'scores' field, return the highest score among predicted labels
        top_score = max(scores) if scores else 0.0

        return {
            "labels": list(final_labels) or ["unknown"], # Return a flat list of base intents
            "scores": top_score,
            "intent": intent_data # Keep the detailed original data
        }