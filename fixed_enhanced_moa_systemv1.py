#!/usr/bin/env python3


import asyncio
import os
import time
import json
import hashlib
import logging
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Union, Set, AsyncGenerator
from dataclasses import dataclass, asdict, field
from enum import Enum
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('enhanced_moa_ttft')

# ============================================================================
# SECTION 1: ENHANCED DATA CLASSES AND ENUMS (unchanged)
# ============================================================================

class Provider(Enum):
    """Supported providers"""
    TOGETHER = "together"
    OLLAMA = "ollama"

class OptimizationType(Enum):
    """Enhanced optimization types"""
    BASELINE = "baseline"
    SMART_QUERY_ROUTING = "smart_query_routing"
    STREAMING_INCREMENTAL_AGGREGATION = "streaming_incremental_aggregation"
    ENHANCED_CACHING = "enhanced_caching"
    STREAMING_SEMANTIC_DEDUP = "streaming_semantic_dedup"

class QueryComplexity(Enum):
    """Query complexity levels"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    EXPERT = "expert"

class QueryDomain(Enum):
    """Query domain categories"""
    MATH = "mathematics"
    CODING = "programming" 
    CREATIVE = "creative_writing"
    FACTUAL = "factual_knowledge"
    REASONING = "logical_reasoning"
    ANALYSIS = "analysis_synthesis"
    CONVERSATIONAL = "conversation"

@dataclass
class ComplexityMetrics:
    """Detailed complexity assessment"""
    overall_complexity: QueryComplexity
    domain: QueryDomain
    cognitive_load: float
    domain_specificity: float
    reasoning_depth: float
    creativity_required: float
    confidence: float

@dataclass
class ResponseMetadata:
    """Metadata for tracking response characteristics"""
    content: str
    model: str
    arrival_time: float
    word_count: int
    unique_words: Set[str]
    content_hash: str
    key_phrases: List[str]
    domain_indicators: Dict[str, float]
    quality_score: float = 0.0

@dataclass
class SemanticCluster:
    """Represents a cluster of semantically similar responses"""
    representative: ResponseMetadata
    members: List[ResponseMetadata] = field(default_factory=list)
    cluster_id: str = ""
    confidence: float = 0.0

@dataclass
class CacheEntry:
    """Enhanced cache entry with semantic information"""
    query_hash: str
    semantic_hash: str
    response: str
    metrics: Any
    timestamp: datetime
    query_complexity: ComplexityMetrics
    access_count: int = 0
    last_accessed: datetime = None

@dataclass
class MoAConfig:
    
    # Core architecture
    architecture: str = "traditional_moa"
    layers: int = 3  # ✅ THIS IS NOW PROPERLY USED
    
    # Model configurations
    traditional_proposers: List[str] = field(default_factory=lambda: [
        "qwen2.5:14b", "llama3.1:8b", "mistral:7b", 
        "qwen2.5:7b", "wizardlm2:7b", "deepseek-coder:6.7b"
    ])
    aggregator_model: str = "llama3.1:8b"
    
    # Provider settings
    provider: Provider = Provider.OLLAMA
    
    # Model parameters
    temperature: float = 0.7
    max_tokens: int = 512

@dataclass
class TTFTTracker:
    """Enhanced TTFT tracking"""
    start_time: float = 0
    first_token_time: float = 0
    total_time: float = 0
    streaming_updates: int = 0
    
    def reset(self):
        self.start_time = 0
        self.first_token_time = 0
        self.total_time = 0
        self.streaming_updates = 0
    
    def start(self):
        self.start_time = time.time()
    
    def mark_first_token(self):
        if self.first_token_time == 0:
            self.first_token_time = time.time()
    
    def mark_streaming_update(self):
        self.streaming_updates += 1
    
    def end(self):
        self.total_time = time.time() - self.start_time
    
    def get_ttft(self):
        if self.first_token_time and self.start_time:
            return self.first_token_time - self.start_time
        return 0

@dataclass
class EnhancedMoAMetrics:
    ttft: float
    total_time: float
    proposer_count: int
    proposers_used: int
    layers_executed: int
    optimization_method: str
    cache_hit: bool = False
    streaming_updates: int = 0
    quality_score: float = 0.8
    data_integrity: float = 1.0
    efficiency_gain: str = ""
    semantic_clusters: int = 0
    early_termination: bool = False



class AdvancedComplexityAssessor:
    
    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'
        }
        
        self.domain_keywords = {
            QueryDomain.MATH: {
                'simple': ['add', 'subtract', 'multiply', 'divide', '+', '-', '*', '/', 'calculate'],
                'medium': ['equation', 'solve', 'derivative', 'integral', 'probability', 'statistics'],
                'complex': ['theorem', 'proof', 'differential', 'topology', 'matrix', 'eigenvalue'],
                'expert': ['galois', 'homomorphism', 'manifold', 'stochastic', 'quaternion']
            },
            QueryDomain.CODING: {
                'simple': ['print', 'variable', 'loop', 'if', 'function', 'hello world'],
                'medium': ['algorithm', 'data structure', 'database', 'API', 'framework'],
                'complex': ['optimization', 'concurrency', 'distributed', 'architecture', 'design pattern'],
                'expert': ['compiler', 'kernel', 'garbage collector', 'byzantine fault', 'consensus algorithm']
            },
            QueryDomain.REASONING: {
                'simple': ['what', 'when', 'where', 'who', 'define'],
                'medium': ['why', 'how', 'compare', 'contrast', 'analyze'],
                'complex': ['evaluate', 'synthesize', 'critique', 'justify', 'predict'],
                'expert': ['paradigm', 'epistemological', 'dialectical', 'meta-analysis']
            }
        }
    
    def assess_complexity(self, query: str) -> ComplexityMetrics:
        query_lower = query.lower()
        
        # Domain classification
        domain = self._classify_domain(query_lower)
        
        # Multi-dimensional analysis
        cognitive_load = self._assess_cognitive_load(query_lower, domain)
        domain_specificity = self._assess_domain_specificity(query_lower, domain)
        reasoning_depth = self._assess_reasoning_depth(query_lower)
        creativity_required = self._assess_creativity_requirement(query_lower, domain)
        
        # Overall complexity synthesis
        overall_complexity, confidence = self._synthesize_complexity(
            cognitive_load, domain_specificity, reasoning_depth, creativity_required
        )
        
        return ComplexityMetrics(
            overall_complexity=overall_complexity,
            domain=domain,
            cognitive_load=cognitive_load,
            domain_specificity=domain_specificity,
            reasoning_depth=reasoning_depth,
            creativity_required=creativity_required,
            confidence=confidence
        )
    
    def _classify_domain(self, query: str) -> QueryDomain:
        """Classify query domain using keyword matching"""
        domain_scores = {}
        
        for domain, difficulty_keywords in self.domain_keywords.items():
            score = 0
            for difficulty, keywords in difficulty_keywords.items():
                for keyword in keywords:
                    if keyword in query:
                        weight = {'simple': 1, 'medium': 2, 'complex': 3, 'expert': 4}[difficulty]
                        score += weight
            domain_scores[domain] = score
        
        # Fallback classification
        if not any(domain_scores.values()):
            if any(pattern in query for pattern in ['create', 'write', 'generate', 'story', 'poem']):
                return QueryDomain.CREATIVE
            elif any(pattern in query for pattern in ['code', 'program', 'function', 'algorithm']):
                return QueryDomain.CODING
            elif any(pattern in query for pattern in ['solve', 'calculate', 'math', 'equation']):
                return QueryDomain.MATH
            elif any(pattern in query for pattern in ['analyze', 'evaluate', 'reason', 'logic']):
                return QueryDomain.REASONING
            else:
                return QueryDomain.CONVERSATIONAL
        
        return max(domain_scores, key=domain_scores.get)
    
    def _assess_cognitive_load(self, query: str, domain: QueryDomain) -> float:
        """Assess cognitive complexity requirements"""
        load_score = 0.0
        
        # Length factor (non-linear)
        word_count = len(query.split())
        length_factor = min(1.0, np.log(word_count + 1) / np.log(100))
        load_score += length_factor * 0.3
        
        # Multi-step indicators
        multi_step_patterns = [
            r'\b(step by step|first.*then.*finally)\b',
            r'\b(part \d+|section \d+|phase \d+)\b'
        ]
        multi_step_count = sum(1 for pattern in multi_step_patterns if re.search(pattern, query))
        load_score += min(0.4, multi_step_count * 0.2)
        
        # Abstract thinking indicators
        abstract_patterns = ['concept', 'theory', 'principle', 'philosophy', 'implications']
        abstract_score = sum(0.1 for pattern in abstract_patterns if pattern in query)
        load_score += min(0.3, abstract_score)
        
        return min(1.0, load_score)
    
    def _assess_domain_specificity(self, query: str, domain: QueryDomain) -> float:
        if domain not in self.domain_keywords:
            return 0.3
        
        specificity_score = 0.0
        for difficulty, keywords in self.domain_keywords[domain].items():
            matches = sum(1 for keyword in keywords if keyword in query)
            if matches > 0:
                difficulty_weight = {'simple': 0.2, 'medium': 0.5, 'complex': 0.8, 'expert': 1.0}[difficulty]
                specificity_score += matches * difficulty_weight
        
        return min(1.0, specificity_score)
    
    def _assess_reasoning_depth(self, query: str) -> float:
        reasoning_score = 0.0
        
        # Causal reasoning
        causal_patterns = ['because', 'therefore', 'consequently', 'as a result', 'leads to']
        causal_score = sum(0.15 for pattern in causal_patterns if pattern in query)
        reasoning_score += min(0.4, causal_score)
        
        # Comparative reasoning
        comparative_patterns = ['compare', 'contrast', 'versus', 'better than', 'trade-off']
        comp_score = sum(0.1 for pattern in comparative_patterns if pattern in query)
        reasoning_score += min(0.3, comp_score)
        
        # Critical thinking indicators
        critical_patterns = ['evaluate', 'critique', 'analyze', 'assess', 'examine']
        critical_score = sum(0.1 for pattern in critical_patterns if pattern in query)
        reasoning_score += min(0.3, critical_score)
        
        return min(1.0, reasoning_score)
    
    def _assess_creativity_requirement(self, query: str, domain: QueryDomain) -> float:
        creativity_score = 0.0
        
        # Domain-based creativity
        if domain == QueryDomain.CREATIVE:
            creativity_score += 0.6
        elif domain in [QueryDomain.CODING, QueryDomain.ANALYSIS]:
            creativity_score += 0.3
        
        # Creative task indicators
        creative_patterns = ['create', 'generate', 'design', 'invent', 'brainstorm', 'innovative']
        creative_matches = sum(0.1 for pattern in creative_patterns if pattern in query)
        creativity_score += min(0.4, creative_matches)
        
        return min(1.0, creativity_score)
    
    def _synthesize_complexity(self, cognitive_load: float, domain_specificity: float,
                              reasoning_depth: float, creativity_required: float) -> Tuple[QueryComplexity, float]:
        
        weights = {
            'cognitive_load': 0.3,
            'domain_specificity': 0.25,
            'reasoning_depth': 0.3,
            'creativity_required': 0.15
        }
        
        overall_score = (
            cognitive_load * weights['cognitive_load'] +
            domain_specificity * weights['domain_specificity'] +
            reasoning_depth * weights['reasoning_depth'] +
            creativity_required * weights['creativity_required']
        )
        
        # Confidence based on signal consistency
        scores = [cognitive_load, domain_specificity, reasoning_depth, creativity_required]
        score_variance = np.var(scores)
        confidence = max(0.3, 1.0 - score_variance)
        
        # Map to complexity levels
        if overall_score < 0.25:
            complexity = QueryComplexity.SIMPLE
        elif overall_score < 0.5:
            complexity = QueryComplexity.MEDIUM
        elif overall_score < 0.75:
            complexity = QueryComplexity.COMPLEX
        else:
            complexity = QueryComplexity.EXPERT
        
        return complexity, confidence



@dataclass
class ModelCapabilities:

    name: str
    specializations: List[QueryDomain]
    performance_scores: Dict[QueryDomain, float]
    latency_tier: int  # 1=fastest, 5=slowest
    reliability_score: float

class SmartModelSelector:

    
    def __init__(self):
        self.model_capabilities = {
            # OLLAMA MODELS
            "qwen2.5:14b": ModelCapabilities(
                name="qwen2.5:14b",
                specializations=[QueryDomain.REASONING, QueryDomain.ANALYSIS],
                performance_scores={
                    QueryDomain.REASONING: 0.9,
                    QueryDomain.ANALYSIS: 0.85,
                    QueryDomain.MATH: 0.8,
                    QueryDomain.CODING: 0.75,
                    QueryDomain.CREATIVE: 0.7,
                    QueryDomain.CONVERSATIONAL: 0.8
                },
                latency_tier=4,
                reliability_score=0.95
            ),
            "llama3.1:8b": ModelCapabilities(
                name="llama3.1:8b",
                specializations=[QueryDomain.CONVERSATIONAL, QueryDomain.REASONING],
                performance_scores={
                    QueryDomain.REASONING: 0.8,
                    QueryDomain.ANALYSIS: 0.75,
                    QueryDomain.MATH: 0.7,
                    QueryDomain.CODING: 0.8,
                    QueryDomain.CREATIVE: 0.85,
                    QueryDomain.CONVERSATIONAL: 0.9
                },
                latency_tier=3,
                reliability_score=0.9
            ),
            "mistral:7b": ModelCapabilities(
                name="mistral:7b",
                specializations=[QueryDomain.REASONING, QueryDomain.ANALYSIS],
                performance_scores={
                    QueryDomain.REASONING: 0.85,
                    QueryDomain.ANALYSIS: 0.8,
                    QueryDomain.MATH: 0.75,
                    QueryDomain.CODING: 0.7,
                    QueryDomain.CREATIVE: 0.6,
                    QueryDomain.CONVERSATIONAL: 0.7
                },
                latency_tier=2,
                reliability_score=0.85
            ),
            "qwen2.5:7b": ModelCapabilities(
                name="qwen2.5:7b",
                specializations=[QueryDomain.MATH],
                performance_scores={
                    QueryDomain.REASONING: 0.75,
                    QueryDomain.ANALYSIS: 0.7,
                    QueryDomain.MATH: 0.85,
                    QueryDomain.CODING: 0.7,
                    QueryDomain.CREATIVE: 0.65,
                    QueryDomain.CONVERSATIONAL: 0.75
                },
                latency_tier=2,
                reliability_score=0.8
            ),
            "wizardlm2:7b": ModelCapabilities(
                name="wizardlm2:7b",
                specializations=[QueryDomain.CODING, QueryDomain.REASONING],
                performance_scores={
                    QueryDomain.REASONING: 0.8,
                    QueryDomain.ANALYSIS: 0.75,
                    QueryDomain.MATH: 0.7,
                    QueryDomain.CODING: 0.9,
                    QueryDomain.CREATIVE: 0.7,
                    QueryDomain.CONVERSATIONAL: 0.7
                },
                latency_tier=2,
                reliability_score=0.85
            ),
            "deepseek-coder:6.7b": ModelCapabilities(
                name="deepseek-coder:6.7b",
                specializations=[QueryDomain.CODING],
                performance_scores={
                    QueryDomain.REASONING: 0.7,
                    QueryDomain.ANALYSIS: 0.65,
                    QueryDomain.MATH: 0.75,
                    QueryDomain.CODING: 0.95,
                    QueryDomain.CREATIVE: 0.5,
                    QueryDomain.CONVERSATIONAL: 0.6
                },
                latency_tier=1,
                reliability_score=0.9
            ),
            
            # TOGETHER AI MODELS
            "Qwen/Qwen2.5-72B-Instruct-Turbo": ModelCapabilities(
                name="Qwen/Qwen2.5-72B-Instruct-Turbo",
                specializations=[QueryDomain.REASONING, QueryDomain.ANALYSIS],
                performance_scores={
                    QueryDomain.REASONING: 0.95,
                    QueryDomain.ANALYSIS: 0.93,
                    QueryDomain.MATH: 0.9,
                    QueryDomain.CODING: 0.85,
                    QueryDomain.CREATIVE: 0.8,
                    QueryDomain.CONVERSATIONAL: 0.92
                },
                latency_tier=5,
                reliability_score=0.98
            ),
            "meta-llama/Llama-3.3-70B-Instruct-Turbo": ModelCapabilities(
                name="meta-llama/Llama-3.3-70B-Instruct-Turbo",
                specializations=[QueryDomain.CONVERSATIONAL, QueryDomain.REASONING],
                performance_scores={
                    QueryDomain.REASONING: 0.93,
                    QueryDomain.ANALYSIS: 0.88,
                    QueryDomain.MATH: 0.85,
                    QueryDomain.CODING: 0.87,
                    QueryDomain.CREATIVE: 0.95,
                    QueryDomain.CONVERSATIONAL: 0.97
                },
                latency_tier=5,
                reliability_score=0.96
            ),
            "deepseek-ai/DeepSeek-V3": ModelCapabilities(
                name="deepseek-ai/DeepSeek-V3",
                specializations=[QueryDomain.CODING, QueryDomain.REASONING],
                performance_scores={
                    QueryDomain.REASONING: 0.9,
                    QueryDomain.ANALYSIS: 0.88,
                    QueryDomain.MATH: 0.92,
                    QueryDomain.CODING: 0.98,
                    QueryDomain.CREATIVE: 0.75,
                    QueryDomain.CONVERSATIONAL: 0.82
                },
                latency_tier=4,
                reliability_score=0.95
            ),
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": ModelCapabilities(
                name="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                specializations=[QueryDomain.REASONING, QueryDomain.CONVERSATIONAL],
                performance_scores={
                    QueryDomain.REASONING: 0.92,
                    QueryDomain.ANALYSIS: 0.87,
                    QueryDomain.MATH: 0.83,
                    QueryDomain.CODING: 0.85,
                    QueryDomain.CREATIVE: 0.9,
                    QueryDomain.CONVERSATIONAL: 0.94
                },
                latency_tier=5,
                reliability_score=0.94
            ),
            "Qwen/Qwen2.5-7B-Instruct-Turbo": ModelCapabilities(
                name="Qwen/Qwen2.5-7B-Instruct-Turbo",
                specializations=[QueryDomain.MATH, QueryDomain.REASONING],
                performance_scores={
                    QueryDomain.REASONING: 0.82,
                    QueryDomain.ANALYSIS: 0.8,
                    QueryDomain.MATH: 0.88,
                    QueryDomain.CODING: 0.78,
                    QueryDomain.CREATIVE: 0.75,
                    QueryDomain.CONVERSATIONAL: 0.85
                },
                latency_tier=1,
                reliability_score=0.88
            ),
            "mistralai/Mixtral-8x7B-Instruct-v0.1": ModelCapabilities(
                name="mistralai/Mixtral-8x7B-Instruct-v0.1",
                specializations=[QueryDomain.REASONING, QueryDomain.ANALYSIS],
                performance_scores={
                    QueryDomain.REASONING: 0.88,
                    QueryDomain.ANALYSIS: 0.9,
                    QueryDomain.MATH: 0.82,
                    QueryDomain.CODING: 0.83,
                    QueryDomain.CREATIVE: 0.87,
                    QueryDomain.CONVERSATIONAL: 0.86
                },
                latency_tier=3,
                reliability_score=0.91
            )
        }
        
        self.model_usage_count = {model: 0 for model in self.model_capabilities.keys()}
    
    def select_optimal_models(self, complexity_metrics: ComplexityMetrics, available_models: List[str]) -> List[str]:
        
        if complexity_metrics.overall_complexity == QueryComplexity.SIMPLE:
            target_count = 2
        elif complexity_metrics.overall_complexity == QueryComplexity.MEDIUM:
            target_count = 3
        elif complexity_metrics.overall_complexity == QueryComplexity.COMPLEX:
            target_count = 4
        else:  # EXPERT
            target_count = 5
        
        model_scores = {}
        target_domain = complexity_metrics.domain
        
        for model_name in available_models:
            if model_name not in self.model_capabilities:
                logger.warning(f"Unknown model in capabilities: {model_name}")
                continue
            
            model = self.model_capabilities[model_name]
            score = 0.0
            

            domain_score = model.performance_scores.get(target_domain, 0.5)
            score += domain_score * 0.4
            

            score += model.reliability_score * 0.3
            

            if target_domain in model.specializations:
                score += 0.2
            

            max_usage = max(self.model_usage_count.values()) if self.model_usage_count.values() else 1
            usage_penalty = self.model_usage_count[model_name] / max_usage if max_usage > 0 else 0
            score += (1 - usage_penalty) * 0.1
            
            model_scores[model_name] = score
        
        # Fallback if no models found
        if not model_scores:
            logger.error(f" No models found in capabilities for: {available_models}")
            return available_models[:target_count]
        
        # Select top models
        sorted_models = sorted(model_scores.keys(), key=lambda x: model_scores[x], reverse=True)
        selected_models = sorted_models[:target_count]
        
        # Update usage tracking
        for model in selected_models:
            self.model_usage_count[model] += 1
        
        return selected_models



class SemanticSimilarityEngine:
    
    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been'
        }
    
    def extract_metadata(self, content: str, model: str, arrival_time: float) -> ResponseMetadata:

        
        words = self._extract_meaningful_words(content)
        unique_words = set(words)
        word_count = len(words)
        content_hash = self._compute_content_hash(content)
        key_phrases = self._extract_key_phrases(content)
        domain_indicators = self._classify_domain_indicators(words)
        
        return ResponseMetadata(
            content=content,
            model=model,
            arrival_time=arrival_time,
            word_count=word_count,
            unique_words=unique_words,
            content_hash=content_hash,
            key_phrases=key_phrases,
            domain_indicators=domain_indicators
        )
    
    def _extract_meaningful_words(self, text: str) -> List[str]:

        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        
        meaningful_words = []
        for word in words:
            if (len(word) > 2 and 
                word not in self.stop_words and 
                not word.isdigit() and
                word.isalpha()):
                meaningful_words.append(word)
        
        return meaningful_words
    
    def _compute_content_hash(self, content: str) -> str:

        normalized = re.sub(r'\s+', ' ', content.lower().strip())
        normalized = re.sub(r'[^\w\s]', '', normalized)
        return hashlib.md5(normalized.encode()).hexdigest()[:16]
    
    def _extract_key_phrases(self, content: str) -> List[str]:

        key_phrases = []
        
        # Capitalized sequences
        words = content.split()
        for i, word in enumerate(words):
            if word[0].isupper() and len(word) > 3:
                phrase = word
                j = i + 1
                while j < len(words) and j < i + 3:
                    if words[j][0].isupper() or words[j].lower() in {'of', 'the', 'and'}:
                        phrase += " " + words[j]
                        j += 1
                    else:
                        break
                key_phrases.append(phrase.strip())
        
        return list(set(key_phrases))
    
    def _classify_domain_indicators(self, words: List[str]) -> Dict[str, float]:

        domain_keywords = {
            'technical': {'algorithm', 'implementation', 'code', 'function', 'method'},
            'analytical': {'analysis', 'examine', 'evaluate', 'assess', 'compare'},
            'creative': {'create', 'design', 'innovative', 'artistic', 'imaginative'}
        }
        
        domain_scores = {}
        total_words = len(words)
        word_set = set(words)
        
        for domain, keywords in domain_keywords.items():
            matches = len(word_set & keywords)
            domain_scores[domain] = matches / total_words if total_words > 0 else 0
        
        return domain_scores
    
    def calculate_semantic_similarity(self, meta1: ResponseMetadata, meta2: ResponseMetadata) -> float:

        
        if meta1.content_hash == meta2.content_hash:
            return 1.0
        
        # Word overlap similarity
        word_overlap = self._jaccard_similarity(meta1.unique_words, meta2.unique_words)
        
        # Key phrase similarity
        phrase_sim = self._phrase_similarity(meta1.key_phrases, meta2.key_phrases)
        
        # Domain similarity
        domain_sim = self._domain_similarity(meta1.domain_indicators, meta2.domain_indicators)
        
        # Structural similarity
        structural_sim = self._structural_similarity(meta1, meta2)
        
        # Weighted combination
        overall_similarity = (
            word_overlap * 0.4 +
            phrase_sim * 0.3 +
            domain_sim * 0.2 +
            structural_sim * 0.1
        )
        
        return min(1.0, overall_similarity)
    
    def _jaccard_similarity(self, set1: Set[str], set2: Set[str]) -> float:

        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def _phrase_similarity(self, phrases1: List[str], phrases2: List[str]) -> float:

        if not phrases1 and not phrases2:
            return 1.0
        if not phrases1 or not phrases2:
            return 0.0
        
        norm_phrases1 = {phrase.lower().strip() for phrase in phrases1}
        norm_phrases2 = {phrase.lower().strip() for phrase in phrases2}
        
        return self._jaccard_similarity(norm_phrases1, norm_phrases2)
    
    def _domain_similarity(self, domains1: Dict[str, float], domains2: Dict[str, float]) -> float:

        values1 = np.array(list(domains1.values()))
        values2 = np.array(list(domains2.values()))
        
        if np.linalg.norm(values1) == 0 or np.linalg.norm(values2) == 0:
            return 0.0
        
        cosine_sim = np.dot(values1, values2) / (np.linalg.norm(values1) * np.linalg.norm(values2))
        return max(0.0, cosine_sim)
    
    def _structural_similarity(self, meta1: ResponseMetadata, meta2: ResponseMetadata) -> float:

        len_ratio = min(meta1.word_count, meta2.word_count) / max(meta1.word_count, meta2.word_count)
        
        richness1 = len(meta1.unique_words) / meta1.word_count if meta1.word_count > 0 else 0
        richness2 = len(meta2.unique_words) / meta2.word_count if meta2.word_count > 0 else 0
        richness_sim = 1 - abs(richness1 - richness2)
        
        return (len_ratio + richness_sim) / 2



class EnhancedSemanticCache:

    
    def __init__(self, max_size: int = 1000, ttl_hours: int = 24):
        self.cache: Dict[str, CacheEntry] = {}
        self.max_size = max_size
        self.ttl = timedelta(hours=ttl_hours)
        self.semantic_engine = SemanticSimilarityEngine()
        self.complexity_assessor = AdvancedComplexityAssessor()
        
        # Semantic similarity threshold for cache hits
        self.semantic_threshold = 0.85
        
        # Time-sensitive patterns
        self.time_sensitive_patterns = [
            r'\b(today|now|current|latest|recent|this week|this month)\b',
            r'\b(news|weather|stock|price|rate)\b',
            r'\b(what.*happening|what.*new)\b'
        ]
    
    def _generate_cache_key(self, query: str) -> str:

        return hashlib.md5(query.lower().strip().encode()).hexdigest()
    
    def _generate_semantic_hash(self, query: str, complexity: ComplexityMetrics) -> str:

        # Extract meaningful words
        words = self.semantic_engine._extract_meaningful_words(query)
        
        # Create semantic signature
        semantic_features = [
            complexity.domain.value,
            complexity.overall_complexity.value,
            str(sorted(words[:10]))  # Top 10 meaningful words
        ]
        
        semantic_string = '|'.join(semantic_features)
        return hashlib.md5(semantic_string.encode()).hexdigest()[:12]
    
    def _is_time_sensitive(self, query: str) -> bool:

        query_lower = query.lower()
        return any(re.search(pattern, query_lower) for pattern in self.time_sensitive_patterns)
    
    def _cleanup_expired(self):

        current_time = datetime.now()
        expired_keys = []
        
        for key, entry in self.cache.items():
            if current_time - entry.timestamp > self.ttl:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.cache[key]
    
    def _evict_least_used(self):

        if len(self.cache) <= self.max_size:
            return
        
        # Sort by access count and last accessed time
        sorted_entries = sorted(
            self.cache.items(),
            key=lambda x: (x[1].access_count, x[1].last_accessed or x[1].timestamp)
        )
        
        # Remove 10% of least used entries
        evict_count = max(1, len(self.cache) // 10)
        for i in range(evict_count):
            key = sorted_entries[i][0]
            del self.cache[key]
    
    def get(self, query: str) -> Optional[Tuple[str, Any]]:

        
        # Clean up expired entries
        self._cleanup_expired()
        
        # Check if query is time-sensitive
        if self._is_time_sensitive(query):
            return None
        
        # Generate keys
        cache_key = self._generate_cache_key(query)
        complexity = self.complexity_assessor.assess_complexity(query)
        semantic_hash = self._generate_semantic_hash(query, complexity)
        
        # Exact match first
        if cache_key in self.cache:
            entry = self.cache[cache_key]
            entry.access_count += 1
            entry.last_accessed = datetime.now()
            logger.info(f"🎯 Exact cache hit for query")
            return entry.response, entry.metrics
        
        # Semantic similarity search
        for entry in self.cache.values():
            # Skip if different complexity level
            if entry.query_complexity.overall_complexity != complexity.overall_complexity:
                continue
            
            # Check semantic hash similarity
            if entry.semantic_hash == semantic_hash:
                entry.access_count += 1
                entry.last_accessed = datetime.now()
                logger.info(f"🎯 Semantic cache hit (hash match)")
                return entry.response, entry.metrics
        
        # Detailed semantic similarity check for near misses
        query_words = set(self.semantic_engine._extract_meaningful_words(query))
        
        for entry in self.cache.values():
            if entry.query_complexity.domain == complexity.domain:
                # Extract words from cached query (approximate)
                cached_words = set(entry.semantic_hash.split('|')[-1].strip('[]').replace("'", "").split(', ')[:10])
                
                if query_words and cached_words:
                    similarity = len(query_words & cached_words) / len(query_words | cached_words)
                    
                    if similarity > self.semantic_threshold:
                        entry.access_count += 1
                        entry.last_accessed = datetime.now()
                        logger.info(f"🎯 Semantic cache hit (similarity: {similarity:.2f})")
                        return entry.response, entry.metrics
        
        return None
    
    def put(self, query: str, response: str, metrics: Any):

        
        # Don't cache time-sensitive queries
        if self._is_time_sensitive(query):
            return
        
        # Generate keys and metadata
        cache_key = self._generate_cache_key(query)
        complexity = self.complexity_assessor.assess_complexity(query)
        semantic_hash = self._generate_semantic_hash(query, complexity)
        
        # Create cache entry
        entry = CacheEntry(
            query_hash=cache_key,
            semantic_hash=semantic_hash,
            response=response,
            metrics=metrics,
            timestamp=datetime.now(),
            query_complexity=complexity,
            access_count=1,
            last_accessed=datetime.now()
        )
        
        # Store in cache
        self.cache[cache_key] = entry
        
        # Maintain cache size
        self._evict_least_used()
        
        logger.info(f"💾 Cached response for {complexity.domain.value} query ({complexity.overall_complexity.value})")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        if not self.cache:
            return {"size": 0, "domains": {}, "complexity_distribution": {}}
        
        domain_counts = Counter(entry.query_complexity.domain.value for entry in self.cache.values())
        complexity_counts = Counter(entry.query_complexity.overall_complexity.value for entry in self.cache.values())
        
        return {
            "size": len(self.cache),
            "domains": dict(domain_counts),
            "complexity_distribution": dict(complexity_counts),
            "avg_access_count": sum(entry.access_count for entry in self.cache.values()) / len(self.cache)
        }



class ProviderInterface:

    
    @staticmethod
    async def create(provider: Provider):

        if provider == Provider.TOGETHER:
            return TogetherProvider()
        elif provider == Provider.OLLAMA:
            return OllamaProvider()
        else:
            raise ValueError(f"Unknown provider: {provider}")

class TogetherProvider:

    
    def __init__(self):
        try:
            import together
            self.client = together.Together(api_key=os.environ.get("TOGETHER_API_KEY"))
            self.executor = ThreadPoolExecutor(max_workers=10)
        except ImportError:
            raise ImportError("Together SDK not installed. Install with: pip install together")
    
    async def generate(self, model: str, messages: List[Dict], temperature: float, max_tokens: int) -> str:

        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                lambda: self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Together API error: {e}")
            return ""
    
    async def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)

class OllamaProvider:

    
    def __init__(self):
        try:
            import ollama
            self.client = ollama.AsyncClient()
        except ImportError:
            raise ImportError("Ollama SDK not installed. Install with: pip install ollama")
    
    async def generate(self, model: str, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        """Generate response using Ollama"""
        try:
            response = await self.client.chat(
                model=model,
                messages=messages,
                options={
                    'temperature': temperature,
                    'num_predict': max_tokens
                }
            )
            return response['message']['content']
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return ""
    
    async def cleanup(self):
        """Cleanup resources"""
        pass



class EnhancedMoACore:

    
    def __init__(self, config: MoAConfig):
        self.config = config
        self.ttft_tracker = TTFTTracker()
        self.provider = None
        
        # Enhanced components
        self.complexity_assessor = AdvancedComplexityAssessor()
        self.model_selector = SmartModelSelector()
        self.semantic_engine = SemanticSimilarityEngine()
        self.cache = EnhancedSemanticCache()
        
        # Layer-specific prompts
        self.layer_aggregation_prompt = """You have been provided with a set of responses from various models to the user query. Your task is to synthesize these responses into a single, higher-quality response. Critically evaluate the information provided, recognizing that some may be biased or incorrect. Your response should offer a refined, accurate, and comprehensive reply.

Responses from previous layer:"""
        
        self.final_aggregation_prompt = """You have been provided with a set of responses from various models to the user query. Your task is to synthesize these responses into a single, high-quality response. Critically evaluate the information provided, recognizing that some may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses from models:"""
    
    async def initialize(self):
        """Initialize provider"""
        self.provider = await ProviderInterface.create(self.config.provider)
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.provider:
            await self.provider.cleanup()
    
    async def _generate_proposer_response(self, model: str, prompt: str, temperature: float) -> str:
        """Generate single proposer response"""
        messages = [{"role": "user", "content": prompt}]
        
        response = await self.provider.generate(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.config.max_tokens
        )
        return response
    
    async def _generate_layer_response(self, model: str, prompt: str, system_prompt: str = None) -> str:
        """Generate response for any layer"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = await self.provider.generate(
            model=model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        return response
    
    def _create_layer_prompt(self, previous_responses: List[str], user_prompt: str, is_final_layer: bool = False) -> str:
        """Create prompt for aggregation layers"""
        
        if is_final_layer:
            aggregation_prompt = self.final_aggregation_prompt + "\n\n"
        else:
            aggregation_prompt = self.layer_aggregation_prompt + "\n\n"
        
        for i, response in enumerate(previous_responses):
            if response and response.strip():
                aggregation_prompt += f"Response {i+1}:\n{response}\n\n"
        
        aggregation_prompt += f"User Query: {user_prompt}\n\nSynthesize the above responses:"
        return aggregation_prompt
    
    async def _execute_layer(self, layer_idx: int, models: List[str], input_prompt: str, 
                           previous_responses: List[str] = None, optimization_type: str = "baseline") -> List[str]:
        """Execute a single layer of MoA"""
        
        logger.info(f"🔄 Executing Layer {layer_idx + 1}/{self.config.layers}")
        
        is_final_layer = (layer_idx == self.config.layers - 1)
        
        if is_final_layer:
            layer_prompt = self._create_layer_prompt(previous_responses, input_prompt, is_final_layer=True)
            final_response = await self._generate_layer_response(
                self.config.aggregator_model, 
                layer_prompt
            )
            return [final_response] if final_response else []
        
        else:
            if layer_idx == 0:
                prompt_for_models = input_prompt
                generate_func = lambda m, p: self._generate_proposer_response(m, p, self.config.temperature)
            else:
                layer_prompt = self._create_layer_prompt(previous_responses, input_prompt, is_final_layer=False)
                prompt_for_models = layer_prompt
                generate_func = lambda m, p: self._generate_layer_response(m, p)
            
            tasks = [asyncio.create_task(generate_func(model, prompt_for_models)) for model in models]
            
            if "streaming" in optimization_type and "incremental" in optimization_type:
                responses = []
                for task in asyncio.as_completed(tasks):
                    try:
                        response = await task
                        if response and response.strip():
                            responses.append(response)
                            
                            # Early termination
                            if len(responses) >= 4:
                                logger.info(f"⚡ Layer {layer_idx + 1} early termination: {len(responses)} responses")
                                # Cancel remaining tasks
                                for remaining_task in tasks:
                                    if not remaining_task.done():
                                        remaining_task.cancel()
                                break
                    except Exception as e:
                        logger.error(f"Error in Layer {layer_idx + 1} streaming: {e}")
                        continue
                
                return responses
            else:
                # Standard parallel execution
                responses = await asyncio.gather(*tasks, return_exceptions=True)
                return [r for r in responses if isinstance(r, str) and r.strip()]

    
    async def run_baseline(self, user_prompt: str) -> Tuple[str, EnhancedMoAMetrics]:
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"🚀 Running baseline MoA with {self.config.layers} layers")
        
        current_responses = []
        models_used_per_layer = []
        
        # Execute all layers sequentially
        for layer_idx in range(self.config.layers):
            if layer_idx == self.config.layers - 1:
                # Final layer: Single aggregator
                models = [self.config.aggregator_model]
            else:
                # All other layers: All models
                models = self.config.traditional_proposers
            
            layer_responses = await self._execute_layer(
                layer_idx, models, user_prompt, current_responses if layer_idx > 0 else None, optimization_type="baseline"
            )
            
            current_responses = layer_responses
            models_used_per_layer.append(len(layer_responses))
            
            logger.info(f"✅ Layer {layer_idx + 1} completed: {len(layer_responses)} responses")
            
            if not current_responses:
                break
        
        if current_responses:
            final_response = current_responses[0] if current_responses else "Error: No final response"
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No responses received"
        
        self.ttft_tracker.end()
        
        total_models_used = sum(models_used_per_layer)
        total_possible = len(self.config.traditional_proposers) * (self.config.layers - 1) + 1  # Layers 1 to n-1 + final
        
        metrics = EnhancedMoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=models_used_per_layer[0] if models_used_per_layer else 0,
            layers_executed=self.config.layers,  # ✅ ACTUAL LAYERS EXECUTED
            optimization_method="baseline",
            data_integrity=total_models_used / total_possible if total_possible > 0 else 0
        )
        
        logger.info(f"🎯 Baseline {self.config.layers}-Layer MoA TTFT: {metrics.ttft:.3f}s")
        return final_response, metrics
    
    async def run_smart_query_routing(self, user_prompt: str) -> Tuple[str, EnhancedMoAMetrics]:
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"🚀 Running smart query routing with {self.config.layers} layers")
        
        current_responses = []
        models_used_per_layer = []
        
        # Execute all layers
        for layer_idx in range(self.config.layers):
            if layer_idx == 0:
                prompt_for_layer = user_prompt
            else:
                is_final_layer = (layer_idx == self.config.layers - 1)
                prompt_for_layer = self._create_layer_prompt(current_responses, user_prompt, is_final_layer)
            
            if layer_idx == self.config.layers - 1:
                # Final layer: Single aggregator
                models = [self.config.aggregator_model]
            else:
                # Select models for non-final layers
                complexity_metrics = self.complexity_assessor.assess_complexity(prompt_for_layer)
                models = self.model_selector.select_optimal_models(
                    complexity_metrics, self.config.traditional_proposers
                )
                logger.info(f"🎯 Selected {len(models)} models for Layer {layer_idx + 1}: {models}")
            
            layer_responses = await self._execute_layer(
                layer_idx, models, user_prompt, current_responses if layer_idx > 0 else None, optimization_type="smart_routing"
            )
            
            current_responses = layer_responses
            models_used_per_layer.append(len(layer_responses))
            
            if not current_responses:
                break
        
        # ⚡ TTFT MARKED AFTER ALL LAYERS COMPLETE
        if current_responses:
            final_response = current_responses[0]
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No final response"
        
        self.ttft_tracker.end()
        
        total_models_used = sum(models_used_per_layer)
        
        metrics = EnhancedMoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=models_used_per_layer[0] if models_used_per_layer else 0,
            layers_executed=self.config.layers,
            optimization_method="smart_query_routing",
            data_integrity=total_models_used / (len(self.config.traditional_proposers) * (self.config.layers - 1) + 1),
            efficiency_gain=f"Selected models per layer: {models_used_per_layer}"
        )
        
        return final_response, metrics
    
    async def run_streaming_incremental_aggregation(self, user_prompt: str) -> Tuple[str, EnhancedMoAMetrics]:
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"🚀 Running streaming incremental aggregation with {self.config.layers} layers")
        
        current_responses = []
        models_used_per_layer = []
        streaming_updates = 0
        
        # Execute layers with streaming optimizations
        for layer_idx in range(self.config.layers):
            if layer_idx == self.config.layers - 1:
                models = [self.config.aggregator_model]
            else:
                models = self.config.traditional_proposers
            
            layer_responses = await self._execute_layer(
                layer_idx, models, user_prompt, current_responses if layer_idx > 0 else None, optimization_type="streaming_incremental_aggregation"
            )
            
            current_responses = layer_responses
            models_used_per_layer.append(len(layer_responses))
            
            if len(layer_responses) >= 2 and layer_idx < self.config.layers - 1:
                streaming_updates += 1
                logger.info(f"📈 Streaming update in Layer {layer_idx + 1}: {len(layer_responses)} responses")
            
            if not current_responses:
                break
        
        # ⚡ TTFT MARKED AFTER ALL LAYERS COMPLETE
        if current_responses:
            final_response = current_responses[0]
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No final response"
        
        self.ttft_tracker.end()
        
        total_models_used = sum(models_used_per_layer)
        total_possible = len(self.config.traditional_proposers) * (self.config.layers - 1) + 1
        
        metrics = EnhancedMoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=models_used_per_layer[0] if models_used_per_layer else 0,
            layers_executed=self.config.layers,
            optimization_method="streaming_incremental_aggregation",
            streaming_updates=streaming_updates,
            data_integrity=total_models_used / total_possible if total_possible > 0 else 0,
            early_termination=any(mu < len(self.config.traditional_proposers) for mu in models_used_per_layer[:-1])
        )
        
        return final_response, metrics
    
    async def run_enhanced_caching(self, user_prompt: str) -> Tuple[str, EnhancedMoAMetrics]:
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"🚀 Running enhanced caching with {self.config.layers} layers")
        
        current_responses = []
        models_used_per_layer = []
        cache_hits = 0
        
        for layer_idx in range(self.config.layers):
            if layer_idx == 0:
                input_key = user_prompt
            else:
                is_final_layer = (layer_idx == self.config.layers - 1)
                layer_prompt = self._create_layer_prompt(current_responses, user_prompt, is_final_layer)
                input_key = layer_prompt
            
            cached_result = self.cache.get(input_key)
            if cached_result:
                cached_response, _ = cached_result
                layer_responses = json.loads(cached_response)
                cache_hits += 1
                logger.info(f"🎯 Cache hit for Layer {layer_idx + 1}")
            else:
                if layer_idx == self.config.layers - 1:
                    models = [self.config.aggregator_model]
                else:
                    models = self.config.traditional_proposers
                
                layer_responses = await self._execute_layer(
                    layer_idx, models, user_prompt, current_responses if layer_idx > 0 else None, optimization_type="enhanced_caching"
                )
                self.cache.put(input_key, json.dumps(sorted(layer_responses)), None)
                logger.info(f"💾 Cache miss for Layer {layer_idx + 1} - cached new response")
            
            current_responses = layer_responses
            models_used_per_layer.append(len(layer_responses))
            
            if not current_responses:
                break
        

        if current_responses:
            final_response = current_responses[0]
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No final response"
        
        self.ttft_tracker.end()
        
        metrics = EnhancedMoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=models_used_per_layer[0] if models_used_per_layer else 0,
            layers_executed=self.config.layers,
            optimization_method="enhanced_caching",
            cache_hit=cache_hits > 0,
            data_integrity=1.0,
            efficiency_gain=f"{cache_hits}/{self.config.layers} layers cached"
        )
        
        return final_response, metrics
    
    async def run_streaming_semantic_dedup(self, user_prompt: str) -> Tuple[str, EnhancedMoAMetrics]:
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"🚀 Running streaming semantic dedup with {self.config.layers} layers")
        
        current_responses = []
        models_used_per_layer = []
        total_semantic_clusters = 0
        early_terminations = 0
        
        for layer_idx in range(self.config.layers):
            if layer_idx == self.config.layers - 1:
                # Final layer
                layer_responses = await self._execute_layer(
                    layer_idx, [self.config.aggregator_model], user_prompt, current_responses, optimization_type="semantic_dedup"
                )
            else:

                if layer_idx == 0:
                    prompt_for_layer = user_prompt
                    generate_func = self._generate_proposer_with_metadata
                else:
                    prompt_for_layer = self._create_layer_prompt(current_responses, user_prompt, False)
                    generate_func = self._generate_aggregator_with_metadata
                
                tasks = [asyncio.create_task(generate_func(model, prompt_for_layer)) for model in self.config.traditional_proposers]
                
                unique_clusters = []
                processed_hashes = set()
                similarity_threshold = 0.75
                
                for task in asyncio.as_completed(tasks):
                    try:
                        response_data = await task
                        if not response_data or not response_data.get('content') or not response_data['success']:
                            continue
                        
                        metadata = self.semantic_engine.extract_metadata(
                            response_data['content'], 
                            response_data['model'], 
                            time.time()
                        )
                        
                        if metadata.content_hash in processed_hashes:
                            logger.info(f"⚠️ Skipping exact duplicate from {response_data['model']}")
                            continue
                        
                        is_unique = True
                        for cluster in unique_clusters:
                            similarity = self.semantic_engine.calculate_semantic_similarity(
                                metadata, cluster.representative
                            )
                            if similarity > similarity_threshold:
                                cluster.members.append(metadata)
                                logger.info(f"🔎 Added to existing cluster (similarity: {similarity:.2f})")
                                is_unique = False
                                break
                        
                        if is_unique:
                            new_cluster = SemanticCluster(
                                representative=metadata,
                                members=[],
                                cluster_id=f"cluster_{len(unique_clusters) + 1}",
                                confidence=0.8
                            )
                            unique_clusters.append(new_cluster)
                            processed_hashes.add(metadata.content_hash)
                            
                            logger.info(f"✨ New unique cluster #{len(unique_clusters)}")
                            
                            # Early termination if sufficient diversity
                            if len(unique_clusters) >= 4:
                                logger.info(f"🎯 Early termination in Layer {layer_idx + 1}: sufficient unique clusters")
                                # Cancel remaining tasks
                                for remaining_task in tasks:
                                    if not remaining_task.done():
                                        remaining_task.cancel()
                                early_terminations += 1
                                break
                    except Exception as e:
                        logger.error(f"Error processing response in Layer {layer_idx + 1}: {e}")
                        continue
                
                layer_responses = [cluster.representative.content for cluster in unique_clusters]
                total_semantic_clusters += len(unique_clusters)
            
            current_responses = layer_responses
            models_used_per_layer.append(len(layer_responses))
            
            logger.info(f"✅ Layer {layer_idx + 1} completed: {len(layer_responses)} responses")
            
            if not current_responses:
                break
        

        if current_responses:
            final_response = current_responses[0]
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No final response"
        
        self.ttft_tracker.end()
        
        total_models_used = sum(models_used_per_layer)
        
        metrics = EnhancedMoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=models_used_per_layer[0] if models_used_per_layer else 0,
            layers_executed=self.config.layers,
            optimization_method="streaming_semantic_dedup",
            semantic_clusters=total_semantic_clusters,
            data_integrity=total_models_used / (len(self.config.traditional_proposers) * (self.config.layers - 1) + 1),
            efficiency_gain=f"Total clusters: {total_semantic_clusters}, Early terms: {early_terminations}",
            early_termination=early_terminations > 0
        )
        
        return final_response, metrics
    
    async def _generate_proposer_with_metadata(self, model: str, prompt: str) -> Dict[str, Any]:
        start_time = time.time()
        
        try:
            content = await self._generate_proposer_response(model, prompt, self.config.temperature)
            
            return {
                'content': content,
                'model': model,
                'latency': time.time() - start_time,
                'success': True
            }
        except Exception as e:
            return {
                'content': '',
                'model': model,
                'latency': time.time() - start_time,
                'success': False,
                'error': str(e)
            }
    
    async def _generate_aggregator_with_metadata(self, model: str, prompt: str) -> Dict[str, Any]:
        start_time = time.time()
        
        try:
            content = await self._generate_layer_response(model, prompt)
            
            return {
                'content': content,
                'model': model,
                'latency': time.time() - start_time,
                'success': True
            }
        except Exception as e:
            return {
                'content': '',
                'model': model,
                'latency': time.time() - start_time,
                'success': False,
                'error': str(e)
            }



class EnhancedMoAOptimizationSystem:
    
    def __init__(self, config: MoAConfig):
        self.config = config
        self.core = EnhancedMoACore(config)
    
    async def initialize(self):
        await self.core.initialize()
    
    async def cleanup(self):
        await self.core.cleanup()
    
    async def run_with_optimization(self, 
                                   user_prompt: str,
                                   optimization: OptimizationType) -> Tuple[str, EnhancedMoAMetrics]:
        
        if optimization == OptimizationType.BASELINE:
            return await self.core.run_baseline(user_prompt)
        elif optimization == OptimizationType.SMART_QUERY_ROUTING:
            return await self.core.run_smart_query_routing(user_prompt)
        elif optimization == OptimizationType.STREAMING_INCREMENTAL_AGGREGATION:
            return await self.core.run_streaming_incremental_aggregation(user_prompt)
        elif optimization == OptimizationType.ENHANCED_CACHING:
            return await self.core.run_enhanced_caching(user_prompt)
        elif optimization == OptimizationType.STREAMING_SEMANTIC_DEDUP:
            return await self.core.run_streaming_semantic_dedup(user_prompt)
        else:
            raise ValueError(f"Unknown optimization: {optimization}")
    
    async def benchmark_all_optimizations(self):
   
        
        test_query = "Analyze the geopolitical implications of renewable energy transition on global supply chains, considering economic, environmental, and social factors. Provide a comprehensive assessment that includes: 1) Current state analysis of major renewable technologies and their supply chain dependencies, 2) Geopolitical shifts resulting from reduced fossil fuel dependence, 3) Economic impacts on traditional energy-exporting nations, 4) Social implications for affected communities, 5) Strategic recommendations for policymakers to manage this transition while maintaining international stability. Support your analysis with specific examples and cite relevant economic theories."        
        optimizations = [
            OptimizationType.BASELINE,
            OptimizationType.SMART_QUERY_ROUTING,
            OptimizationType.STREAMING_INCREMENTAL_AGGREGATION,
            OptimizationType.ENHANCED_CACHING,
            OptimizationType.STREAMING_SEMANTIC_DEDUP
        ]
        
        results = {}
        
        print("\n" + "="*80)
        print(" ENHANCED MOA TTFT OPTIMIZATION SYSTEM - FIXED MULTI-LAYER")
        print(f"Now properly implementing {self.config.layers}-layer architecture as per MoAConfig")
        print("TTFT measured at final layer completion (Layer 3)")
        print("="*80)
        print(f"\nTEST: Benchmarking {self.config.layers}-Layer Optimizations")
        print("-" * 50)
        
        for optimization in optimizations:
            print(f"Testing {optimization.value} ({self.config.layers} layers)...")
            
            try:
                response, metrics = await self.run_with_optimization(test_query, optimization)
                
                results[optimization.value] = {
                    "ttft": metrics.ttft,
                    "total_time": metrics.total_time,
                    "data_integrity": metrics.data_integrity,
                    "cache_hit": metrics.cache_hit,
                    "streaming_updates": metrics.streaming_updates,
                    "efficiency_gain": metrics.efficiency_gain,
                    "semantic_clusters": metrics.semantic_clusters,
                    "early_termination": metrics.early_termination,
                    "layers_executed": metrics.layers_executed
                }
                
                # Test caching second run
                if optimization == OptimizationType.ENHANCED_CACHING:
                    print(f"🧪 Testing {optimization.value}_second_run...")
                    response2, metrics2 = await self.run_with_optimization(test_query, optimization)
                    results[f"{optimization.value}_second_run"] = {
                        "ttft": metrics2.ttft,
                        "total_time": metrics2.total_time,
                        "data_integrity": metrics2.data_integrity,
                        "cache_hit": metrics2.cache_hit,
                        "layers_executed": metrics2.layers_executed
                    }
                
            except Exception as e:
                results[optimization.value] = {
                    "error": str(e),
                    "ttft": 0,
                    "total_time": 0,
                    "data_integrity": 0,
                    "layers_executed": 0
                }
            
            # Small delay between tests
            await asyncio.sleep(1)
        
        # Display results
        print(f"\n📈 Enhanced {self.config.layers}-Layer MoA Benchmark Results:")
        print("Optimization                          TTFT (s)     Layers  Data Integrity  Features")
        print("-" * 95)
        
        for opt_name, result in results.items():
            if "error" not in result:
                features = []
                if result.get("cache_hit"):
                    features.append("Cache Hit")
                if result.get("streaming_updates", 0) > 0:
                    features.append(f"{result['streaming_updates']} Updates")
                if result.get("semantic_clusters", 0) > 0:
                    features.append(f"{result['semantic_clusters']} Clusters")
                if result.get("early_termination"):
                    features.append("Early Term")
                
                feature_str = ", ".join(features) if features else "Standard"
                
                print(f"{opt_name:<35} {result['ttft']:<10.3f}   {result.get('layers_executed', 0):<6}  {result['data_integrity']:<13.1%}   {feature_str}")
            else:
                print(f"{opt_name:<35} ERROR        ERROR   ERROR           {result['error']}")
        
        print(f"\n🎯 CRITICAL CHANGES MADE:")
        print(f"    Now properly executes {self.config.layers} layers as per MoAConfig")
        print(f"    Layer 1: {len(self.config.traditional_proposers)} proposers generate initial responses")
        print(f"    Layer 2: {len(self.config.traditional_proposers)} aggregators refine Layer 1 responses")
        print(f"    Layer 3: 1 final aggregator produces polished output")
        print(f"    TTFT measured when Layer 3 completes (not Layer 1)")
        print(f"    All optimizations maintain multi-layer structure")
        print(f"    Optimizations now applied to all layers where applicable")
        

        cache_stats = self.core.cache.get_stats()
        if cache_stats["size"] > 0:
            print(f"\n Cache Statistics:")
            print(f"   Size: {cache_stats['size']} entries")
            print(f"   Domains: {cache_stats['domains']}")
            print(f"   Complexity: {cache_stats['complexity_distribution']}")
        
        return results


async def main():
    """Main execution function"""
    
    # Select provider
    provider_choice = input("Select provider (together/ollama): ").lower()
    
    if provider_choice == "ollama":
        print("📝 Make sure Ollama is running: ollama serve")
        provider = Provider.OLLAMA
        
        config = MoAConfig(
            architecture="traditional_moa",
            provider=Provider.OLLAMA,
            traditional_proposers=[
                "qwen2.5:14b", "llama3.1:8b", "mistral:7b", 
                "qwen2.5:7b", "wizardlm2:7b", "deepseek-coder:6.7b"
            ],
            aggregator_model="qwen2.5:14b",
            layers=3,  
            temperature=0.7,
            max_tokens=512
        )
    else:
        provider = Provider.TOGETHER
        
        config = MoAConfig(
            architecture="traditional_moa",
            provider=Provider.TOGETHER,
            traditional_proposers=[
                "Qwen/Qwen2.5-72B-Instruct-Turbo",
                "meta-llama/Llama-3.3-70B-Instruct-Turbo", 
                "deepseek-ai/DeepSeek-V3",
                "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                "Qwen/Qwen2.5-7B-Instruct-Turbo",
                "mistralai/Mixtral-8x7B-Instruct-v0.1"
            ],
            aggregator_model="Qwen/Qwen2.5-72B-Instruct-Turbo",
            layers=3,  
            temperature=0.7,
            max_tokens=512
        )
    
    # Initialize enhanced system
    system = EnhancedMoAOptimizationSystem(config)
    
    try:
        await system.initialize()
        
        # Run comprehensive benchmark
        results = await system.benchmark_all_optimizations()
        
        print(f"\n NOW YOUR TTFT MEASUREMENTS REPRESENT:")
        print(f"   ⚡ Complete {config.layers}-layer iterative refinement process")
        print(f"   ⚡ Time from start until Layer {config.layers} produces final output")
        print(f"   ⚡ Proper implementation matching original MoA paper methodology")
        
    except Exception as e:
        logger.error(f"Error running enhanced system: {e}")
        
    finally:
        await system.cleanup()

if __name__ == "__main__":
    asyncio.run(main())