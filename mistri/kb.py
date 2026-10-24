import json
from typing import Dict, Any, List, Optional
from .config import DATA_DIR, MANUALS_DIR

class KnowledgeBase:
    def __init__(self):
        self.catalog = self._load_json(DATA_DIR / "catalog.json", default=[])
        self.glossary = self._load_json(DATA_DIR / "glossary.json", default={})
        self.manuals: Dict[str, Dict[str, Any]] = {}
        self._load_all_manuals()

    def _load_json(self, path, default=None):
        if not path.exists():
            return default if default is not None else {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_all_manuals(self):
        if not MANUALS_DIR.exists():
            return
        for file in MANUALS_DIR.glob("*.json"):
            manual_data = self._load_json(file)
            manual_id = file.stem.replace("_", "-")
            # If the manual has a specific id or matches catalog
            self.manuals[manual_id] = manual_data
            # Also index by actual catalog manual_ids (e.g. kirloskar-1hp)
            if "kirloskar" in manual_id:
                self.manuals["kirloskar-1hp"] = manual_data

    def get_catalog(self) -> List[Dict[str, Any]]:
        return self.catalog

    def get_glossary(self) -> Dict[str, Any]:
        return self.glossary

    def get_manual(self, manual_id: str) -> Optional[Dict[str, Any]]:
        return self.manuals.get(manual_id)

    def find_procedure(self, manual_id: str, procedure_id: str) -> Optional[Dict[str, Any]]:
        manual = self.get_manual(manual_id)
        if not manual:
            return None
        for proc in manual.get("procedures", []):
            if proc.get("id") == procedure_id:
                return proc
        return None

    def get_troubleshooting_symptoms(self, manual_id: str) -> List[Dict[str, Any]]:
        manual = self.get_manual(manual_id)
        if not manual:
            return []
        return manual.get("troubleshooting", [])

    def get_warnings_for_procedure(self, manual_id: str, procedure_id: str) -> List[Dict[str, Any]]:
        manual = self.get_manual(manual_id)
        if not manual:
            return []
        warnings = []
        for w in manual.get("warnings", []):
            if procedure_id in w.get("applies_to", []):
                warnings.append(w)
        return warnings

    def get_keyterms(self, manual_id: str) -> List[str]:
        """Extract high-value keyterms for Saaras ASR (names, parts, vernacular)."""
        terms = set()
        manual = self.get_manual(manual_id)
        if manual:
            info = manual.get("model_info", {})
            if "brand" in info:
                terms.add(info["brand"])
            for part in manual.get("parts", []):
                terms.add(part["name"])
                for alias in part.get("local_aliases", []):
                    terms.add(alias)
        # Add glossary terms
        for cat, translations in self.glossary.items():
            for lang, words in translations.items():
                for word in words:
                    terms.add(word)
        return list(terms)[:50]  # Cap at 50 per Saaras v4 API limits
