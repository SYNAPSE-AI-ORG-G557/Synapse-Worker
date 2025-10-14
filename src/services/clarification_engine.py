"""
Enhanced Clarification Engine for handling ambiguous and unfiltered questions
"""
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

log = logging.getLogger(__name__)

class AmbiguityType(Enum):
    """Types of ambiguity that can be detected"""
    MULTIPLE_OPTIONS = "multiple_options"
    MISSING_CONTEXT = "missing_context"
    UNCLEAR_INTENT = "unclear_intent"
    CONFLICTING_INFO = "conflicting_info"
    VAGUE_REQUEST = "vague_request"
    TECHNICAL_UNCERTAINTY = "technical_uncertainty"

@dataclass
class ClarificationRequest:
    """Structured clarification request"""
    ambiguity_type: AmbiguityType
    original_query: str
    clarification_question: str
    options: List[str]
    context_needed: List[str]
    confidence_score: float

class ClarificationEngine:
    """Enhanced clarification engine for handling ambiguous questions"""
    
    def __init__(self):
        self.ambiguity_patterns = {
            AmbiguityType.MULTIPLE_OPTIONS: [
                r'\b(or|either|both|which|what kind of|what type of)\b',
                r'\b(should i|can i|would you recommend)\b',
                r'\b(best|better|prefer|choice)\b'
            ],
            AmbiguityType.MISSING_CONTEXT: [
                r'\b(it|this|that|them|they)\b.*\b(without|without mentioning|without saying)\b',
                r'\b(help me|assist me|guide me)\b.*\b(but|however|though)\b',
                r'\b(how do i|what should i|where can i)\b.*\b(without|not)\b'
            ],
            AmbiguityType.UNCLEAR_INTENT: [
                r'\b(something|anything|everything|nothing)\b',
                r'\b(whatever|however|whenever|wherever)\b',
                r'\b(just|simply|basically|basically just)\b.*\b(do|make|create|get)\b'
            ],
            AmbiguityType.VAGUE_REQUEST: [
                r'\b(do stuff|do things|handle it|take care of it|figure it out)\b',
                r'\b(make it work|fix it|sort it out|deal with it)\b',
                r'\b(you know|you understand|you get it)\b'
            ],
            AmbiguityType.TECHNICAL_UNCERTAINTY: [
                r'\b(how does|how do|how can|how should)\b.*\b(work|function|operate)\b',
                r'\b(what is|what are|what does|what do)\b.*\b(mean|refer to|stand for)\b',
                r'\b(explain|describe|tell me about)\b.*\b(concept|process|system|method)\b'
            ]
        }
        
        self.clarification_templates = {
            AmbiguityType.MULTIPLE_OPTIONS: {
                "question": "I see you're asking about {topic}. Could you clarify which option you prefer?",
                "options": ["Option A: {option1}", "Option B: {option2}", "Option C: {option3}"]
            },
            AmbiguityType.MISSING_CONTEXT: {
                "question": "I'd be happy to help with {topic}, but I need a bit more context. Could you provide more details about {missing_info}?",
                "options": []
            },
            AmbiguityType.UNCLEAR_INTENT: {
                "question": "I want to make sure I understand correctly. When you say '{vague_phrase}', what specifically would you like me to do?",
                "options": []
            },
            AmbiguityType.VAGUE_REQUEST: {
                "question": "I'd like to help you with {topic}, but could you be more specific about what you need?",
                "options": []
            },
            AmbiguityType.TECHNICAL_UNCERTAINTY: {
                "question": "I can explain {topic}, but what level of detail would be most helpful?",
                "options": ["High-level overview", "Detailed explanation", "Step-by-step guide", "Examples and use cases"]
            }
        }
    
    def analyze_query(self, query: str, context: List[str] = None) -> Optional[ClarificationRequest]:
        """
        Analyze a query for ambiguity and generate clarification request if needed
        """
        query_lower = query.lower()
        context_str = " ".join(context) if context else ""
        
        # Check for ambiguity patterns
        detected_ambiguities = []
        
        for ambiguity_type, patterns in self.ambiguity_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    detected_ambiguities.append(ambiguity_type)
                    break
        
        # Check for conflicting information in context
        if self._has_conflicting_info(context_str):
            detected_ambiguities.append(AmbiguityType.CONFLICTING_INFO)
        
        # If no ambiguity detected, return None
        if not detected_ambiguities:
            return None
        
        # Determine primary ambiguity type
        primary_ambiguity = self._prioritize_ambiguity(detected_ambiguities)
        
        # Generate clarification request
        return self._generate_clarification_request(query, primary_ambiguity, context)
    
    def _has_conflicting_info(self, context: str) -> bool:
        """Check if context contains conflicting information"""
        if not context:
            return False
        
        # Look for contradiction indicators
        contradiction_patterns = [
            r'\b(but|however|although|though|yet|nevertheless)\b',
            r'\b(conflicting|contradictory|different|opposite)\b',
            r'\b(according to.*but|says.*however|states.*though)\b'
        ]
        
        for pattern in contradiction_patterns:
            if re.search(pattern, context, re.IGNORECASE):
                return True
        
        return False
    
    def _prioritize_ambiguity(self, ambiguities: List[AmbiguityType]) -> AmbiguityType:
        """Prioritize ambiguity types by importance"""
        priority_order = [
            AmbiguityType.CONFLICTING_INFO,
            AmbiguityType.MISSING_CONTEXT,
            AmbiguityType.MULTIPLE_OPTIONS,
            AmbiguityType.UNCLEAR_INTENT,
            AmbiguityType.VAGUE_REQUEST,
            AmbiguityType.TECHNICAL_UNCERTAINTY
        ]
        
        for ambiguity_type in priority_order:
            if ambiguity_type in ambiguities:
                return ambiguity_type
        
        return ambiguities[0]  # Fallback to first detected
    
    def _generate_clarification_request(
        self, 
        query: str, 
        ambiguity_type: AmbiguityType, 
        context: List[str]
    ) -> ClarificationRequest:
        """Generate a structured clarification request"""
        
        template = self.clarification_templates[ambiguity_type]
        
        # Extract key information from query
        topic = self._extract_topic(query)
        vague_phrase = self._extract_vague_phrase(query)
        missing_info = self._identify_missing_info(query, context)
        
        # Generate clarification question
        question = template["question"].format(
            topic=topic,
            vague_phrase=vague_phrase,
            missing_info=missing_info
        )
        
        # Generate options if applicable
        options = []
        if template["options"]:
            if ambiguity_type == AmbiguityType.MULTIPLE_OPTIONS:
                # Extract potential options from query
                extracted_options = self._extract_options_from_query(query)
                if len(extracted_options) >= 2:
                    options = [f"Option {chr(65+i)}: {opt}" for i, opt in enumerate(extracted_options[:3])]
                else:
                    options = ["Option A: First choice", "Option B: Second choice", "Option C: Third choice"]
            else:
                options = template["options"]
        
        # Calculate confidence score
        confidence = self._calculate_confidence(query, ambiguity_type, context)
        
        return ClarificationRequest(
            ambiguity_type=ambiguity_type,
            original_query=query,
            clarification_question=question,
            options=options,
            context_needed=missing_info,
            confidence_score=confidence
        )
    
    def _extract_topic(self, query: str) -> str:
        """Extract the main topic from the query"""
        # Simple topic extraction - can be enhanced with NLP
        words = query.split()
        if len(words) > 3:
            return " ".join(words[:3])
        return query[:50] + "..." if len(query) > 50 else query
    
    def _extract_vague_phrase(self, query: str) -> str:
        """Extract vague phrases from the query"""
        vague_patterns = [
            r'\b(something|anything|everything|nothing)\b',
            r'\b(whatever|however|whenever|wherever)\b',
            r'\b(just|simply|basically)\b.*\b(do|make|create|get)\b'
        ]
        
        for pattern in vague_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(0)
        
        return "that"
    
    def _identify_missing_info(self, query: str, context: List[str]) -> List[str]:
        """Identify what information is missing"""
        missing_info = []
        
        # Check for common missing information patterns
        if re.search(r'\b(when|what time|what date)\b', query, re.IGNORECASE):
            missing_info.append("timing or schedule")
        
        if re.search(r'\b(where|what location|what place)\b', query, re.IGNORECASE):
            missing_info.append("location or place")
        
        if re.search(r'\b(who|what person|which person)\b', query, re.IGNORECASE):
            missing_info.append("person or contact")
        
        if re.search(r'\b(how much|what cost|what price)\b', query, re.IGNORECASE):
            missing_info.append("cost or budget")
        
        if not missing_info:
            missing_info.append("specific details")
        
        return missing_info
    
    def _extract_options_from_query(self, query: str) -> List[str]:
        """Extract potential options from the query"""
        # Look for "or" patterns
        or_pattern = r'\b(\w+(?:\s+\w+)*)\s+or\s+(\w+(?:\s+\w+)*)'
        match = re.search(or_pattern, query, re.IGNORECASE)
        
        if match:
            return [match.group(1), match.group(2)]
        
        # Look for numbered lists
        numbered_pattern = r'\b(\d+\.?\s+\w+(?:\s+\w+)*)'
        matches = re.findall(numbered_pattern, query, re.IGNORECASE)
        
        if matches:
            return matches
        
        return []
    
    def _calculate_confidence(self, query: str, ambiguity_type: AmbiguityType, context: List[str]) -> float:
        """Calculate confidence score for the clarification request"""
        base_confidence = 0.7
        
        # Increase confidence based on ambiguity indicators
        if ambiguity_type == AmbiguityType.CONFLICTING_INFO:
            base_confidence += 0.2
        elif ambiguity_type == AmbiguityType.MISSING_CONTEXT:
            base_confidence += 0.15
        elif ambiguity_type == AmbiguityType.MULTIPLE_OPTIONS:
            base_confidence += 0.1
        
        # Adjust based on query length and complexity
        if len(query.split()) > 20:
            base_confidence += 0.05
        
        # Adjust based on context availability
        if not context or len(context) == 0:
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def generate_smart_clarification(self, query: str, context: List[str] = None) -> Dict[str, Any]:
        """
        Generate a smart clarification response that can be used by the system
        """
        clarification_request = self.analyze_query(query, context)
        
        if not clarification_request:
            return {
                "needs_clarification": False,
                "response": None
            }
        
        return {
            "needs_clarification": True,
            "ambiguity_type": clarification_request.ambiguity_type.value,
            "clarification_question": clarification_request.clarification_question,
            "options": clarification_request.options,
            "context_needed": clarification_request.context_needed,
            "confidence_score": clarification_request.confidence_score,
            "suggested_response": self._generate_suggested_response(clarification_request)
        }
    
    def _generate_suggested_response(self, clarification_request: ClarificationRequest) -> str:
        """Generate a suggested response format for the user"""
        if clarification_request.options:
            options_text = "\n".join([f"- {option}" for option in clarification_request.options])
            return f"{clarification_request.clarification_question}\n\nPlease choose from:\n{options_text}"
        else:
            return clarification_request.clarification_question

# Global instance
clarification_engine = ClarificationEngine()









