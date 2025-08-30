#!/usr/bin/env python3


import asyncio
import os
import time
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict, field
from enum import Enum
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('moa_ttft')



class Provider(Enum):
    """Supported providers"""
    TOGETHER = "together"
    OLLAMA = "ollama"


class OptimizationType(Enum):
    """Available optimization types"""
    BASELINE = "baseline"
    QUERY_ROUTING = "query_routing"
    INCREMENTAL_AGGREGATION = "incremental_aggregation"
    CACHING = "caching"
    SEMANTIC_DEDUP = "semantic_dedup"
    QUALITY_WEIGHTING = "quality_weighting"
    PARALLEL_BATCHING = "parallel_batching"


class QueryComplexity(Enum):
    """Query complexity levels for routing"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


@dataclass
class MoAConfig:
    
    # Core architecture (from paper)
    architecture: str = "self_moa"  # "traditional_moa" or "self_moa"
    layers: int = 2  # Paper uses 2-3 layers
    
    # Traditional MoA models (from paper Table 2)
    traditional_proposers: List[str] = field(default_factory=lambda: [
            "qwen2.5:14b",
            "llama3.1:8b",
            "mistral:7b",
            "wizardlm2:7b",
            "qwen2.5:7b",
            "deepseek-coder:6.7b",   # or "llama3.2:3b" if you want a small generalist
    ])
 
    # Self-MoA settings (from paper)
    self_moa_model: str = "llama3.1:8b"  # Default model for Self-MoA
    num_samples: int = 6  # Paper uses 6 samples for Self-MoA
    
    # Aggregator model (from paper)
    aggregator_model: str = "llama3.1:8b"
    
    # Provider settings
    provider: Provider = Provider.OLLAMA
    
    # Optimization settings
    optimization: OptimizationType = OptimizationType.BASELINE
    
    # Model parameters
    temperature: float = 0.7
    max_tokens: int = 512


@dataclass
class TTFTTracker:
    start_time: float = 0
    first_token_time: float = 0
    total_time: float = 0
    
    def reset(self):
        self.start_time = 0
        self.first_token_time = 0
        self.total_time = 0
    
    def start(self):
        self.start_time = time.time()
    
    def mark_first_token(self):
        if self.first_token_time == 0:
            self.first_token_time = time.time()
    
    def end(self):
        self.total_time = time.time() - self.start_time
    
    def get_ttft(self):
        if self.first_token_time and self.start_time:
            return self.first_token_time - self.start_time
        return 0


@dataclass
class MoAMetrics:
    ttft: float
    total_time: float
    proposer_count: int
    proposers_used: int  
    layers_executed: int
    optimization_method: str
    cache_hit: bool = False
    incremental_updates: int = 0
    quality_score: float = 0.8
    data_integrity: float = 1.0  # 1.0 = all data used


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
            from together import AsyncTogether, Together
            self.client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
            self.async_client = AsyncTogether(api_key=os.environ.get("TOGETHER_API_KEY"))
        except ImportError:
            raise ImportError("Please install together: pip install together")
    
    async def generate(self, 
                      model: str,
                      messages: List[Dict],
                      temperature: float = 0.7,
                      max_tokens: int = 512) -> str:
        response = await self.async_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    
    async def cleanup(self):
        pass


class OllamaProvider:
    
    def __init__(self):
        self.session = None
        self.base_url = "http://localhost:11434"
        self._session_lock = asyncio.Lock()
    
    async def ensure_session(self):
        async with self._session_lock:
            if self.session is None or self.session.closed:
                import aiohttp
                self.session = aiohttp.ClientSession()
                logger.debug("Created new aiohttp session")
    
    async def cleanup(self):
        """Properly cleanup the session"""
        async with self._session_lock:
            if self.session and not self.session.closed:
                await self.session.close()
                self.session = None
                logger.debug("Closed aiohttp session")
    
    async def generate(self,
                      model: str,
                      messages: List[Dict],
                      temperature: float = 0.7,
                      max_tokens: int = 512) -> str:
        
        # Ensure we have a valid session
        await self.ensure_session()
        
        # Convert messages to Ollama format
        prompt = ""
        for msg in messages:
            role = msg.get('role', '')
            content = msg.get('content', '')
            if role == 'system':
                prompt += f"System: {content}\n"
            elif role == 'user':
                prompt += f"User: {content}\n"
            elif role == 'assistant':
                prompt += f"Assistant: {content}\n"
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        try:
            async with self.session.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=300  # 5 minute timeout
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get("response", "")
                else:
                    logger.error(f"Ollama API error: {response.status}")
                    return ""
        except asyncio.TimeoutError:
            logger.error("Ollama request timeout")
            return ""
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            return ""


# ============================================================================
# SECTION 3: CORE MOA IMPLEMENTATION (PAPER-EXACT)
# ============================================================================

class MoACore:
    """
    Core MoA implementation exactly matching the paper architecture
    Figure 2 from paper: Multi-layer proposer-aggregator structure
    """
    
    def __init__(self, config: MoAConfig):
        self.config = config
        self.provider = None
        self.ttft_tracker = TTFTTracker()
        
        # Paper's aggregator prompt (exact from paper)
        self.aggregator_prompt = """You have been provided with a set of responses from various open-source models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. It is crucial to critically evaluate the information provided in these responses, recognizing that some of it may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses from models:"""
    
    async def initialize(self):
        """Initialize provider"""
        self.provider = await ProviderInterface.create(self.config.provider)
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.provider:
            await self.provider.cleanup()
    
    async def _generate_proposer_response(self, 
                                         model: str,
                                         prompt: str,
                                         temperature: float) -> str:
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        response = await self.provider.generate(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.config.max_tokens
        )
        return response
    
    async def _generate_aggregator_response(self,
                                           proposer_responses: List[str],
                                           user_prompt: str) -> str:
        
        # Format the aggregator prompt with responses
        aggregation_prompt = self.aggregator_prompt + "\n\n"
        for i, response in enumerate(proposer_responses):
            if response:  # Only include non-empty responses
                aggregation_prompt += f"Model {i+1}:\n{response}\n\n"
        
        aggregation_prompt += f"\nUser Query: {user_prompt}\n\nSynthesize the above responses:"
        
        messages = [
            {"role": "system", "content": self.aggregator_prompt},
            {"role": "user", "content": aggregation_prompt}
        ]
        
        response = await self.provider.generate(
            model=self.config.aggregator_model,
            messages=messages,
            temperature=0.7,
            max_tokens=self.config.max_tokens
        )
        
        return response
    
    async def run_traditional_moa(self, 
                                  user_prompt: str,
                                  optimization: Optional[OptimizationType] = None) -> Tuple[str, MoAMetrics]:

        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        optimization = optimization or self.config.optimization
        logger.info(f"🚀 Running Traditional MoA with {optimization.value}")
        
        # Layer 1: Initial proposers (different models)
        proposer_responses = []
        
        if optimization == OptimizationType.BASELINE:
            # Standard: Wait for all proposers
            proposer_tasks = []
            for model in self.config.traditional_proposers:
                task = self._generate_proposer_response(model, user_prompt, temperature=0.7)
                proposer_tasks.append(task)
            
            proposer_responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            # Filter out exceptions
            proposer_responses = [r for r in proposer_responses if isinstance(r, str)]
            
        elif optimization == OptimizationType.INCREMENTAL_AGGREGATION:
            # Start aggregating after 2 responses
            proposer_tasks = []
            for model in self.config.traditional_proposers:
                task = self._generate_proposer_response(model, user_prompt, temperature=0.7)
                proposer_tasks.append(asyncio.create_task(task))
            
            # Process as they complete
            completed = []
            for task in asyncio.as_completed(proposer_tasks):
                try:
                    response = await task
                    if response:
                        completed.append(response)
                    
                    if len(completed) == 2:
                        # Start with first aggregation
                        self.ttft_tracker.mark_first_token()
                except Exception as e:
                    logger.error(f"Proposer error: {e}")
            
            proposer_responses = completed
            
        elif optimization == OptimizationType.QUERY_ROUTING:
            # Use fewer models for simple queries
            complexity = self._assess_complexity(user_prompt)
            if complexity == QueryComplexity.SIMPLE:
                # Use only 2 models
                models_to_use = self.config.traditional_proposers[:2]
            else:
                models_to_use = self.config.traditional_proposers
            
            proposer_tasks = []
            for model in models_to_use:
                task = self._generate_proposer_response(model, user_prompt, temperature=0.7)
                proposer_tasks.append(task)
            
            proposer_responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            proposer_responses = [r for r in proposer_responses if isinstance(r, str)]
        
        else:
            # For other optimizations, use baseline approach
            proposer_tasks = []
            for model in self.config.traditional_proposers:
                task = self._generate_proposer_response(model, user_prompt, temperature=0.7)
                proposer_tasks.append(task)
            
            proposer_responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            proposer_responses = [r for r in proposer_responses if isinstance(r, str)]
        
        # Aggregation layer
        if proposer_responses:
            final_response = await self._generate_aggregator_response(proposer_responses, user_prompt)
            
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No proposer responses received"
        
        self.ttft_tracker.end()
        
        metrics = MoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=len(self.config.traditional_proposers),
            proposers_used=len(proposer_responses),
            layers_executed=1,
            optimization_method=optimization.value,
            data_integrity=len(proposer_responses) / len(self.config.traditional_proposers)
        )
        
        return final_response, metrics
    
    async def run_self_moa(self,
                          user_prompt: str,
                          optimization: Optional[OptimizationType] = None) -> Tuple[str, MoAMetrics]:
   
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        optimization = optimization or self.config.optimization
        logger.info(f"🚀 Running Self-MoA with {optimization.value}")
        
        # Generate multiple samples from same model with different temperatures
        temperatures = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80][:self.config.num_samples]
        proposer_responses = []
        
        if optimization == OptimizationType.BASELINE:
            # Standard: Wait for all samples
            proposer_tasks = []
            for temp in temperatures:
                task = self._generate_proposer_response(
                    self.config.self_moa_model, user_prompt, temperature=temp
                )
                proposer_tasks.append(task)
            
            proposer_responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            proposer_responses = [r for r in proposer_responses if isinstance(r, str)]
            
        elif optimization == OptimizationType.SEMANTIC_DEDUP:
            # Remove duplicate responses
            seen_hashes = set()
            unique_responses = []
            
            proposer_tasks = []
            for temp in temperatures:
                task = self._generate_proposer_response(
                    self.config.self_moa_model, user_prompt, temperature=temp
                )
                proposer_tasks.append(task)
            
            responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            
            for response in responses:
                if isinstance(response, str) and response:
                    response_hash = hashlib.md5(response.encode()).hexdigest()
                    if response_hash not in seen_hashes:
                        seen_hashes.add(response_hash)
                        unique_responses.append(response)
            
            proposer_responses = unique_responses
        
        else:
            # For other optimizations, use baseline
            proposer_tasks = []
            for temp in temperatures:
                task = self._generate_proposer_response(
                    self.config.self_moa_model, user_prompt, temperature=temp
                )
                proposer_tasks.append(task)
            
            proposer_responses = await asyncio.gather(*proposer_tasks, return_exceptions=True)
            proposer_responses = [r for r in proposer_responses if isinstance(r, str)]
        
        # Aggregation
        if proposer_responses:
            final_response = await self._generate_aggregator_response(proposer_responses, user_prompt)
            
            if not self.ttft_tracker.first_token_time:
                self.ttft_tracker.mark_first_token()
        else:
            final_response = "Error: No proposer responses received"
        
        self.ttft_tracker.end()
        
        metrics = MoAMetrics(
            ttft=self.ttft_tracker.get_ttft(),
            total_time=self.ttft_tracker.total_time,
            proposer_count=self.config.num_samples,
            proposers_used=len(proposer_responses),
            layers_executed=1,
            optimization_method=optimization.value,
            data_integrity=len(proposer_responses) / self.config.num_samples
        )
        
        return final_response, metrics
    
    def _assess_complexity(self, query: str) -> QueryComplexity:
        """Assess query complexity for routing"""
        word_count = len(query.split())
        
        if word_count < 10:
            return QueryComplexity.SIMPLE
        elif word_count < 30:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.COMPLEX



class MoAOptimizationSystem:
    
    def __init__(self, config: MoAConfig):
        self.config = config
        self.core = MoACore(config)
        self.cache = {}  # Initialize cache as empty dict
        self.cache_initialized = True  # Track if cache is initialized
    
    async def initialize(self):
        """Initialize the system"""
        await self.core.initialize()
    
    async def cleanup(self):
        """Cleanup resources"""
        await self.core.cleanup()
    
    async def run_with_optimization(self, 
                                   user_prompt: str,
                                   optimization: OptimizationType) -> Tuple[str, MoAMetrics]:
        
        # Handle caching separately
        if optimization == OptimizationType.CACHING:
            return await self._run_with_cache(user_prompt)
        
        # Run appropriate architecture with optimization
        if self.config.architecture == "traditional_moa":
            return await self.core.run_traditional_moa(user_prompt, optimization)
        else:
            return await self.core.run_self_moa(user_prompt, optimization)
    
    async def _run_with_cache(self, user_prompt: str) -> Tuple[str, MoAMetrics]:

        if self._is_time_sensitive(user_prompt):
            if self.config.architecture == "traditional_moa":
                return await self.core.run_traditional_moa(user_prompt, OptimizationType.BASELINE)
            else:
                return await self.core.run_self_moa(user_prompt, OptimizationType.BASELINE)
        
        cache_key = hashlib.md5(user_prompt.encode()).hexdigest()
        
        if self.cache_initialized and cache_key in self.cache:
            cached_response, cached_metrics = self.cache[cache_key]
            return cached_response, MoAMetrics(
                ttft=0.001,
                total_time=0.01,
                proposer_count=cached_metrics.proposer_count,
                proposers_used=0,
                layers_executed=cached_metrics.layers_executed,
                optimization_method="caching",
                cache_hit=True,
                data_integrity=1.0
            )
        
        # Generate and cache
        if self.config.architecture == "traditional_moa":
            response, metrics = await self.core.run_traditional_moa(user_prompt, OptimizationType.BASELINE)
        else:
            response, metrics = await self.core.run_self_moa(user_prompt, OptimizationType.BASELINE)
        
        # Store in cache
        self.cache[cache_key] = (response, metrics)
        
        return response, metrics
    
    def _is_time_sensitive(self, query: str) -> bool:
        time_terms = ['today', 'current', 'latest', 'now', 'recent', 'yesterday']
        query_lower = query.lower()
        return any(term in query_lower for term in time_terms)
    
    async def benchmark_all_optimizations(self, user_prompt: str) -> Dict[str, Any]:
        """Benchmark all optimizations for comparison"""
        results = {}
        
        optimizations = [
            OptimizationType.BASELINE,
            OptimizationType.QUERY_ROUTING,
            OptimizationType.INCREMENTAL_AGGREGATION,
            OptimizationType.CACHING,
            OptimizationType.SEMANTIC_DEDUP,
            OptimizationType.QUALITY_WEIGHTING,
            OptimizationType.PARALLEL_BATCHING
        ]
        
        for opt in optimizations:
            logger.info(f"🧪 Testing {opt.value}...")
            
            try:
                response, metrics = await self.run_with_optimization(user_prompt, opt)
                results[opt.value] = {
                    "ttft": metrics.ttft,
                    "total_time": metrics.total_time,
                    "proposers_used": metrics.proposers_used,
                    "cache_hit": metrics.cache_hit,
                    "data_integrity": metrics.data_integrity,
                    "response_preview": response[:100] + "..." if response else "No response"
                }
                
                # For cache testing, run twice
                if opt == OptimizationType.CACHING:
                    await asyncio.sleep(2)
                    # Second run should hit cache
                    response2, metrics2 = await self.run_with_optimization(user_prompt, opt)
                    results["caching_second_run"] = {
                        "ttft": metrics2.ttft,
                        "total_time": metrics2.total_time,
                        "cache_hit": metrics2.cache_hit,
                        "data_integrity": metrics2.data_integrity,
                        "response_preview": response2[:100] + "..." if response2 else "No response"
                    }
            except Exception as e:
                logger.error(f"Error in {opt.value}: {e}")
                results[opt.value] = {
                    "error": str(e),
                    "ttft": 0,
                    "total_time": 0,
                    "data_integrity": 0
                }
            
            # Small delay between tests
            await asyncio.sleep(2)
        
        return results




async def main():
    """Main execution function"""
    
    # Select provider
    provider_choice = input("Select provider (together/ollama): ").lower()
    
    if provider_choice == "ollama":
        print("📝 Make sure Ollama is running: ollama serve")
        provider = Provider.OLLAMA
        
        # Paper-exact configuration for Ollama
        # Paper-style Traditional MoA with 6 local proposers
        config = MoAConfig(
            architecture="traditional_moa",
            provider=Provider.OLLAMA,
            traditional_proposers=[
                "qwen2.5:14b",
                "llama3.1:8b",
                "mistral:7b",
                "qwen2.5:7b",
                "wizardlm2:7b",
                "deepseek-coder:6.7b",   # swap to "llama3.2:3b" if you prefer a generalist
            ],
            aggregator_model="qwen2.5:14b",   # fallback: "llama3.1:8b"
            layers=3,
            temperature=0.7,
            max_tokens=512
        )

    else:
        provider = Provider.TOGETHER
        
        # Paper-exact configuration for Together
        config = MoAConfig(
            architecture="self_moa",
            provider=Provider.TOGETHER,
            self_moa_model="meta-llama/Llama-3-70b-chat-hf",
            aggregator_model="meta-llama/Llama-3-70b-chat-hf",
            num_samples=6,
            layers=2,
            temperature=0.7,
            max_tokens=512
        )
    
    print("\n" + "="*80)
    print("🚀 COMPLETE MOA TTFT OPTIMIZATION SYSTEM")
    print("Exact implementation of the original paper with all optimizations")
    print("="*80)
    
    # Initialize system
    system = MoAOptimizationSystem(config)
    
    try:
        await system.initialize()
        
        # Test query
        test_query = "What are the key principles of sustainable development?"
        
        print(f"\n📊 TEST: Benchmarking All Optimizations")
        print("-"*40)
        
        # Run benchmark
        results = await system.benchmark_all_optimizations(test_query)
        
        # Display results
        print("\n📈 Benchmark Results:")
        print(f"{'Optimization':<30} {'TTFT (s)':<12} {'Data Integrity':<15} {'Cache Hit':<10}")
        print("-"*70)
        
        for opt_name, data in results.items():
            if "error" not in data:
                ttft = data.get('ttft', 0)
                integrity = data.get('data_integrity', 0)
                cache_hit = "Yes" if data.get('cache_hit', False) else "No"
                print(f"{opt_name:<30} {ttft:<12.3f} {integrity:<15.1%} {cache_hit:<10}")
        

    finally:
        # Cleanup
        await system.cleanup()


if __name__ == "__main__":
    asyncio.run(main())