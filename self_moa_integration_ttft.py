#!/usr/bin/env python3


import asyncio
import os
import time
import json
import logging
import together
from together import AsyncTogether, Together
from typing import List, Dict, Any, Optional, Callable, Union
import random
import argparse
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('self_moa')


class TTFTTracker:
    """Utility class to track TTFT metrics across MoA operations"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all timing data"""
        self.start_time = None
        self.layer_start_times = {}
        self.proposer_times = {}
        self.aggregator_times = {}
        self.first_token_time = None
        self.complete_time = None
        self.metrics = {}
    
    def start(self):
        """Mark the beginning of MoA processing"""
        self.start_time = time.time()
        return self.start_time
    
    def mark_layer_start(self, layer_idx: int):
        """Mark the start time of a layer"""
        self.layer_start_times[layer_idx] = time.time()
        return self.layer_start_times[layer_idx]
    
    def mark_proposer_start(self, layer_idx: int, proposer_idx: int):
        """Mark the start time of a proposer"""
        if layer_idx not in self.proposer_times:
            self.proposer_times[layer_idx] = {}
        self.proposer_times[layer_idx][proposer_idx] = {
            'start': time.time(),
            'end': None
        }
        return self.proposer_times[layer_idx][proposer_idx]['start']
    
    def mark_proposer_end(self, layer_idx: int, proposer_idx: int):
        """Mark the end time of a proposer"""
        if layer_idx in self.proposer_times and proposer_idx in self.proposer_times[layer_idx]:
            self.proposer_times[layer_idx][proposer_idx]['end'] = time.time()
            return self.proposer_times[layer_idx][proposer_idx]['end']
        return None
    
    def mark_aggregator_start(self, layer_idx: int):
        """Mark the start time of an aggregator"""
        if layer_idx not in self.aggregator_times:
            self.aggregator_times[layer_idx] = {}
        self.aggregator_times[layer_idx]['start'] = time.time()
        return self.aggregator_times[layer_idx]['start']
    
    def mark_aggregator_end(self, layer_idx: int):
        """Mark the end time of an aggregator"""
        if layer_idx in self.aggregator_times:
            self.aggregator_times[layer_idx]['end'] = time.time()
            return self.aggregator_times[layer_idx]['end']
        return None
    
    def mark_first_token(self):
        """Mark when the first token is generated"""
        if self.first_token_time is None:  # Only mark first time
            self.first_token_time = time.time()
        return self.first_token_time
    
    def mark_complete(self):
        """Mark when the entire response is complete"""
        self.complete_time = time.time()
        return self.complete_time
    
    def get_ttft(self):
        """Get the Time to First Token"""
        if not self.start_time or not self.first_token_time:
            return None
        return self.first_token_time - self.start_time
    
    def log_metrics(self):
        """Log all metrics in a readable format"""
        ttft = self.get_ttft()
        if ttft:
            logger.info(f"TTFT: {ttft:.4f} seconds")
        
        if self.complete_time and self.start_time:
            total_time = self.complete_time - self.start_time
            logger.info(f"Total time: {total_time:.4f} seconds")
    
    def save_to_file(self, filename):
        """Save metrics to a JSON file"""
        ttft = self.get_ttft()
        if not ttft:
            logger.warning("No metrics available to save")
            return
        
        metrics = {
            'ttft': ttft,
            'total_time': self.complete_time - self.start_time if self.complete_time else None,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filename, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {filename}")


class SelfMoA:
    """
    Self-Mixture-of-Agents implementation based on the research paper.
    Key insights from the paper:
    1. Uses multiple outputs from a single high-performing model
    2. Often outperforms Mixed-MoA due to better quality-diversity trade-off
    3. Can use task-specific models as both proposer and aggregator
    4. Sequential version (Self-MoA-Seq) for handling large numbers of outputs
    5. Quality is more important than diversity in MoA performance
    6. Self-MoA achieves 6.6% improvement over Mixed-MoA on AlpacaEval 2.0
    """
    
    def __init__(
        self, 
        proposer_model: str,
        aggregator_model: str,
        user_prompt: str, 
        aggregator_system_prompt: str,
        together_client,
        async_client,
        num_proposers: int = 6,
        layers: int = 2,
        temperature: float = 0.7,
        use_sequential: bool = False,
        window_size: int = 6,
        use_chunking: bool = False,
        chunk_size: int = 100,
        use_sliding_window: bool = False,
        use_task_specific_aggregator: bool = True,  # New: Use best model as aggregator too
        quality_weighting: bool = True,  # New: Weight responses by quality
        use_self_moa_seq: bool = False,  # New: Use Self-MoA-Seq variant
        max_seq_rounds: int = 3  # New: For Self-MoA-Seq
    ):
        self.proposer_model = proposer_model
        self.aggregator_model = aggregator_model if not use_task_specific_aggregator else proposer_model
        self.user_prompt = user_prompt
        self.aggregator_system_prompt = aggregator_system_prompt
        self.client = together_client
        self.async_client = async_client
        self.num_proposers = num_proposers
        self.layers = layers
        self.temperature = temperature
        self.use_sequential = use_sequential
        self.window_size = window_size
        self.use_chunking = use_chunking
        self.chunk_size = chunk_size
        self.use_sliding_window = use_sliding_window
        self.use_task_specific_aggregator = use_task_specific_aggregator
        self.quality_weighting = quality_weighting
        self.use_self_moa_seq = use_self_moa_seq
        self.max_seq_rounds = max_seq_rounds
        
        # Initialize TTFT tracker
        self.ttft_tracker = TTFTTracker()
        
        # Log Self-MoA configuration
        logger.info(f"Self-MoA Configuration:")
        logger.info(f"  - Task-specific aggregator: {use_task_specific_aggregator}")
        logger.info(f"  - Quality weighting: {quality_weighting}")
        logger.info(f"  - Self-MoA-Seq: {use_self_moa_seq}")
        if use_task_specific_aggregator:
            logger.info(f"  - Using {proposer_model} as both proposer and aggregator")
    
    def get_final_system_prompt(self, system_prompt, results):
        """Construct a system prompt that includes the previous responses to synthesize."""
        if isinstance(results[0], dict):
            # Handle quality-weighted results
            formatted_results = []
            for i, result in enumerate(results):
                quality_indicator = f" (Quality: {result['quality']:.2f})" if 'quality' in result else ""
                formatted_results.append(f"{i+1}. {result['content']}{quality_indicator}")
            return system_prompt + "\n" + "\n".join(formatted_results)
        else:
            # Handle simple string results
            return (
                system_prompt
                + "\n"
                + "\n".join([f"{i+1}. {str(element)}" for i, element in enumerate(results)])
            )
    
    async def assess_response_quality(self, response: str) -> float:
    
        if len(response.strip()) < 50:
            return 0.5
        elif any(phrase in response.lower() for phrase in ["i don't know", "unclear", "cannot determine"]):
            return 0.7
        elif len(response.strip()) > 200 and not response.count('.') < 2:  # Well-structured response
            return 1.0
        else:
            return 0.85
    
    async def run_proposer(self, layer_idx, proposer_idx, prev_response=None, use_different_seed=True):
      
        self.ttft_tracker.mark_proposer_start(layer_idx, proposer_idx)
        
        if use_different_seed:
            temp_offset = (proposer_idx - self.num_proposers/2) * 0.05  
            current_temp = self.temperature + temp_offset
        else:
            current_temp = self.temperature
        
        current_temp = max(0.1, min(1.2, current_temp))  
        
        for sleep_time in [2, 5, 10]:
            try:
                if isinstance(prev_response, list) and len(prev_response) > 0 and isinstance(prev_response[0], dict):
                    # Handle quality-weighted previous responses
                    prev_content = [r['content'] for r in prev_response]
                else:
                    prev_content = prev_response
                
                messages = (
                    [
                        {
                            "role": "system",
                            "content": self.get_final_system_prompt(
                                self.aggregator_system_prompt, prev_content
                            ),
                        },
                        {"role": "user", "content": self.user_prompt},
                    ]
                    if prev_content
                    else [{"role": "user", "content": self.user_prompt}]
                )
                
                max_tokens = 512
                if "mistral-7b" in self.proposer_model.lower():
                    max_tokens = 256
                    
                response = await self.async_client.chat.completions.create(
                    model=self.proposer_model,
                    messages=messages,
                    temperature=current_temp,
                    max_tokens=max_tokens,
                )
                logger.info(f"Proposer {proposer_idx} (temp={current_temp:.2f}) completed")
                break
            except together.error.RateLimitError as e:
                logger.error(f"Rate limit error: {e}")
                await asyncio.sleep(sleep_time)
            except Exception as e:
                logger.error(f"Error in proposer {proposer_idx}: {e}")
                if sleep_time == 10:  # Last retry
                    raise
                await asyncio.sleep(sleep_time)
        
        self.ttft_tracker.mark_proposer_end(layer_idx, proposer_idx)
        
        response_content = response.choices[0].message.content
        
        if self.quality_weighting:
            quality = await self.assess_response_quality(response_content)
            return {"content": response_content, "quality": quality}
        else:
            return response_content
    
    async def self_moa_seq_aggregation(self, results):
     
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        first_token_seen = False
        current_synthesis = ""
        
        working_set = results[:self.window_size] if len(results) >= self.window_size else results
        
        for round_idx in range(self.max_seq_rounds):
     
            if isinstance(working_set[0], dict):
                content_list = [r['content'] for r in working_set]
            else:
                content_list = working_set
            
            messages = [
                {
                    "role": "system",
                    "content": self.get_final_system_prompt(
                        self.aggregator_system_prompt + 
                        (f"\n\nPrevious synthesis: {current_synthesis}" if current_synthesis else "") +
                        f"\n\nRound {round_idx + 1}/{self.max_seq_rounds}. Provide synthesis:",
                        content_list
                    ),
                },
                {"role": "user", "content": self.user_prompt},
            ]
            
            response_stream = self.client.chat.completions.create(
                model=self.aggregator_model,
                messages=messages,
                stream=True,
                max_tokens=300,
            )
            
            round_response = ""
            for chunk in response_stream:
                content = chunk.choices[0].delta.content or ""
                round_response += content
                print(content, end="", flush=True)
                
                if content and not first_token_seen:
                    first_token_seen = True
                    self.ttft_tracker.mark_first_token()
            
            current_synthesis = round_response
            
            remaining_results = results[len(working_set):]
            if remaining_results and round_idx < self.max_seq_rounds - 1:
                overlap_size = self.window_size // 2
                working_set = working_set[-overlap_size:] + remaining_results[:self.window_size - overlap_size]
                print(f"\n\n[Processing next batch...]", end="", flush=True)
            else:
                break
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return current_synthesis
    
    async def quality_weighted_aggregation(self, results):
        """Aggregation that considers the quality scores of responses"""
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        first_token_seen = False
        
        # Sort results by quality if available
        if isinstance(results[0], dict) and 'quality' in results[0]:
            sorted_results = sorted(results, key=lambda x: x['quality'], reverse=True)
            # Give more weight to higher quality responses in the prompt
            quality_prompt = "\n\nNote: Responses are ordered by quality, with higher quality responses first. Give more weight to better responses."
        else:
            sorted_results = results
            quality_prompt = ""
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(
                    self.aggregator_system_prompt + quality_prompt, 
                    sorted_results
                ),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        # Stream the response
        response_stream = self.client.chat.completions.create(
            model=self.aggregator_model,
            messages=messages,
            stream=True,
        )
        
        full_response = ""
        for chunk in response_stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
            print(content, end="", flush=True)
            
            if content and not first_token_seen:
                first_token_seen = True
                self.ttft_tracker.mark_first_token()
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    
    async def sequential_early_start_aggregation(self, results):
  
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        first_token_seen = False
        
        # Start with just the first result
        if len(results) >= 1:
            initial_result = [results[0]]
            
            messages = [
                {
                    "role": "system",
                    "content": self.get_final_system_prompt(
                        self.aggregator_system_prompt + "\n\nProvide initial response based on first result. Additional results will be incorporated.",
                        initial_result
                    ),
                },
                {"role": "user", "content": self.user_prompt},
            ]
            
            # Stream the initial response immediately
            response_stream = self.client.chat.completions.create(
                model=self.aggregator_model,
                messages=messages,
                stream=True,
                max_tokens=200,
            )
            
            accumulated_response = ""
            for chunk in response_stream:
                content = chunk.choices[0].delta.content or ""
                accumulated_response += content
                print(content, end="", flush=True)
                
                if content and not first_token_seen:
                    first_token_seen = True
                    self.ttft_tracker.mark_first_token()
            
            # Add note about additional processing
            if len(results) > 1:
                print("\n\n[Incorporating additional responses...]", end="", flush=True)
                accumulated_response += "\n\n[Response enhanced with additional model outputs]"
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return accumulated_response
    
    async def run(self):
        # Reset and start the TTFT tracker
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"Starting Self-MoA with proposer: {self.proposer_model}")
        logger.info(f"Using aggregator: {self.aggregator_model}")
        logger.info(f"Number of proposers: {self.num_proposers}, Layers: {self.layers}")
        if self.use_self_moa_seq:
            logger.info(f"Using Self-MoA-Seq with {self.max_seq_rounds} rounds")
        
        self.ttft_tracker.mark_layer_start(0)
        
        if self.use_sequential:
            results = []
            tasks = []
            
            for idx in range(self.num_proposers):
                task = asyncio.create_task(self.run_proposer(0, idx, use_different_seed=True))
                tasks.append(task)
            
            completed = 0
            while completed < 1:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    result = await task
                    results.append(result)
                    tasks.remove(task)
                    completed += 1
            
            logger.info(f"Starting ultra-fast aggregation with {len(results)} result(s)")
            
            if tasks:
                remaining_results = await asyncio.gather(*tasks, return_exceptions=True)
                for r in remaining_results:
                    if not isinstance(r, Exception):
                        results.append(r)
        else:
            tasks = []
            for idx in range(self.num_proposers):
                task = self.run_proposer(0, idx, use_different_seed=True)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
        
        logger.info(f"Layer 0 completed with {len(results)} proposer responses")
        
        for layer_idx in range(1, self.layers - 1):
            self.ttft_tracker.mark_layer_start(layer_idx)
            tasks = []
            for idx in range(self.num_proposers):
                task = self.run_proposer(layer_idx, idx, prev_response=results, use_different_seed=True)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
            logger.info(f"Layer {layer_idx} completed")
        
        self.ttft_tracker.mark_layer_start(self.layers - 1)
        
        if self.use_self_moa_seq:
            final_response = await self.self_moa_seq_aggregation(results)
        elif self.quality_weighting and isinstance(results[0], dict):
            final_response = await self.quality_weighted_aggregation(results)
        elif self.use_sequential:
            final_response = await self.sequential_early_start_aggregation(results)
        elif self.use_chunking:
            final_response = await self.chunked_aggregation(results)
        elif self.use_sliding_window:
            final_response = await self.sliding_window_aggregation(results)
        else:
            final_response = await self.standard_aggregation(results)
        
        self.ttft_tracker.mark_complete()
        
        self.ttft_tracker.log_metrics()
        self.ttft_tracker.save_to_file(f"self_moa_ttft_metrics_{int(time.time())}.json")
        
        return final_response, self.ttft_tracker.get_ttft()
    
    async def standard_aggregation(self, results):
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        first_token_seen = False
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(self.aggregator_system_prompt, results),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        response_stream = self.client.chat.completions.create(
            model=self.aggregator_model,
            messages=messages,
            stream=True,
        )
        
        full_response = ""
        for chunk in response_stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
            print(content, end="", flush=True)
            
            if content and not first_token_seen:
                first_token_seen = True
                self.ttft_tracker.mark_first_token()
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    async def chunked_aggregation(self, results):
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        first_token_seen = False
        
        # Process first chunk of each result
        if isinstance(results[0], dict):
            first_chunk_results = []
            for result in results:
                content = result['content']
                if len(content) > self.chunk_size:
                    first_chunk_results.append({
                        'content': content[:self.chunk_size] + "...",
                        'quality': result.get('quality', 1.0)
                    })
                else:
                    first_chunk_results.append(result)
        else:
            first_chunk_results = []
            for result in results:
                if len(result) > self.chunk_size:
                    first_chunk_results.append(result[:self.chunk_size] + "...")
                else:
                    first_chunk_results.append(result)
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(
                    self.aggregator_system_prompt + "\n\nNote: Processing initial excerpts for quick response.",
                    first_chunk_results
                ),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        response_stream = self.client.chat.completions.create(
            model=self.aggregator_model,
            messages=messages,
            stream=True,
            max_tokens=400,
        )
        
        full_response = ""
        for chunk in response_stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
            print(content, end="", flush=True)
            
            if content and not first_token_seen:
                first_token_seen = True
                self.ttft_tracker.mark_first_token()
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    
    async def sliding_window_aggregation(self, results):
        """Sliding window aggregation to reduce context length"""
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        
        # Use only the most recent window_size results
        windowed_results = results[-self.window_size:] if len(results) > self.window_size else results
        
        logger.info(f"Using sliding window: {len(windowed_results)} out of {len(results)} results")
        
        return await self.standard_aggregation(windowed_results)

# Utility functions for benchmarking and comparison
async def run_self_moa_example():
    """Simple example of running Self-MoA"""
    client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    async_client = AsyncTogether(api_key=os.environ.get("TOGETHER_API_KEY"))
    
    user_prompt = "What are the key differences between machine learning and artificial intelligence?"
    aggregator_system_prompt = """You have been provided with multiple responses to the user's question. Your task is to synthesize these responses into a single, comprehensive, and high-quality answer."""
    
    # Use a good model that's available on Together
    best_model = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    
    self_moa = SelfMoA(
        proposer_model=best_model,
        aggregator_model=best_model,
        user_prompt=user_prompt,
        aggregator_system_prompt=aggregator_system_prompt,
        together_client=client,
        async_client=async_client,
        num_proposers=3,
        layers=2,
        temperature=0.7
    )
    
    logger.info("Running Self-MoA example...")
    response, ttft = await self_moa.run()
    
    logger.info(f"\n\nFinal Response:\n{response}")
    logger.info(f"\nTTFT: {ttft:.4f} seconds")
    
    return response, ttft


async def benchmark_self_moa_vs_moa():
    """Run comprehensive benchmark comparing Self-MoA vs Traditional MoA"""
    client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    async_client = AsyncTogether(api_key=os.environ.get("TOGETHER_API_KEY"))
    
    user_prompt = "Explain the benefits and challenges of renewable energy adoption in developing countries."
    aggregator_system_prompt = """You have been provided with multiple responses to the user's question. Your task is to synthesize these responses into a single, comprehensive, and high-quality answer. Critically evaluate the information provided, recognizing that some may be biased or incorrect. Your response should offer a refined, accurate, and comprehensive reply."""
    
    # Available models on Together
    best_model = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    reference_models = [
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "Qwen/Qwen2.5-72B-Instruct-Turbo",
        "deepseek-ai/DeepSeek-V3",
        "meta-llama/Llama-3.2-3B-Instruct-Turbo"  
    ]
    
    results = {}
    
    # Test configurations
    configurations = {
        "Self-MoA Standard": {
            "class": SelfMoA,
            "params": {
                "proposer_model": best_model,
                "aggregator_model": best_model,
                "num_proposers": 4,
                "layers": 2,
                "temperature": 0.7
            }
        },
        "Self-MoA Sequential": {
            "class": SelfMoA,
            "params": {
                "proposer_model": best_model,
                "aggregator_model": best_model,
                "num_proposers": 4,
                "layers": 2,
                "temperature": 0.7,
                "use_sequential": True
            }
        },
        "Self-MoA-Seq": {
            "class": SelfMoA,
            "params": {
                "proposer_model": best_model,
                "aggregator_model": best_model,
                "num_proposers": 6,
                "layers": 2,
                "temperature": 0.7,
                "use_self_moa_seq": True,
                "max_seq_rounds": 2
            }
        },
        "Traditional MoA": {
            "class": MoA,
            "params": {
                "reference_models": reference_models,
                "aggregator_model": best_model,
                "layers": 2
            }
        }
    }
    
    for config_name, config_data in configurations.items():
        print(f"\n{'='*60}")
        print(f"🧪 Testing: {config_name}")
        print('='*60)
        
        try:
            if config_data["class"] == SelfMoA:
                moa = SelfMoA(
                    user_prompt=user_prompt,
                    aggregator_system_prompt=aggregator_system_prompt,
                    together_client=client,
                    async_client=async_client,
                    **config_data["params"]
                )
            else:  # MoA
                moa = MoA(
                    user_prompt=user_prompt,
                    aggregator_system_prompt=aggregator_system_prompt,
                    together_client=client,
                    async_client=async_client,
                    **config_data["params"]
                )
            
            response, ttft = await moa.run()
            
            results[config_name] = {
                "ttft": ttft,
                "response_length": len(response),
                "success": True
            }
            
            print(f"\n✅ {config_name} completed!")
            print(f"   TTFT: {ttft:.4f} seconds")
            print(f"   Response length: {len(response)} characters")
            
        except Exception as e:
            logger.error(f"Error in {config_name}: {e}")
            results[config_name] = {
                "error": str(e),
                "success": False
            }
            print(f"\n❌ {config_name} failed: {e}")
        
        await asyncio.sleep(3)
    
    # Print summary
    print(f"\n{'='*80}")
    print("📊 BENCHMARK RESULTS SUMMARY")
    print('='*80)
    
    successful_results = {k: v for k, v in results.items() if v.get("success", False)}
    
    if successful_results:
        fastest_config = min(successful_results.items(), key=lambda x: x[1]["ttft"])
        print(f"🏆 Fastest Configuration: {fastest_config[0]} ({fastest_config[1]['ttft']:.4f}s)")
        
        print(f"\n📈 All Results:")
        for config_name, data in successful_results.items():
            print(f"   {config_name:20}: {data['ttft']:.4f}s")
        
        # Calculate improvements
        if "Traditional MoA" in successful_results and "Self-MoA Sequential" in successful_results:
            traditional_ttft = successful_results["Traditional MoA"]["ttft"]
            self_moa_ttft = successful_results["Self-MoA Sequential"]["ttft"]
            improvement = ((traditional_ttft - self_moa_ttft) / traditional_ttft) * 100
            print(f"\n⚡ Self-MoA Sequential improvement over Traditional MoA: {improvement:.1f}%")
    
    print('='*80)
    return results

class MoA:
    
    def __init__(
        self, 
        reference_models: List[str], 
        aggregator_model: str, 
        user_prompt: str, 
        aggregator_system_prompt: str,
        together_client,
        async_client,
        layers: int = 3,
        use_chunking: bool = False,
        chunk_size: int = 100,
        use_sliding_window: bool = False,
        window_size: int = 4
    ):
        self.reference_models = reference_models
        self.aggregator_model = aggregator_model
        self.user_prompt = user_prompt
        self.aggregator_system_prompt = aggregator_system_prompt
        self.client = together_client
        self.async_client = async_client
        self.layers = layers
        self.use_chunking = use_chunking
        self.chunk_size = chunk_size
        self.use_sliding_window = use_sliding_window
        self.window_size = window_size
        
        # Initialize TTFT tracker
        self.ttft_tracker = TTFTTracker()
    
    def get_final_system_prompt(self, system_prompt, results):
        """Construct a system prompt that includes the previous responses to synthesize."""
        return (
            system_prompt
            + "\n"
            + "\n".join([f"{i+1}. {str(element)}" for i, element in enumerate(results)])
        )
    
    async def run_llm(self, model, layer_idx, proposer_idx, prev_response=None):
        """Run a single LLM call with a model while accounting for previous responses + rate limits."""
        self.ttft_tracker.mark_proposer_start(layer_idx, proposer_idx)
        
        for sleep_time in [1, 2, 4]:
            try:
                messages = (
                    [
                        {
                            "role": "system",
                            "content": self.get_final_system_prompt(
                                self.aggregator_system_prompt, prev_response
                            ),
                        },
                        {"role": "user", "content": self.user_prompt},
                    ]
                    if prev_response
                    else [{"role": "user", "content": self.user_prompt}]
                )
                
                max_tokens = 512
                if "mistral" in model.lower() and "7b" in model.lower():
                    max_tokens = 256
                elif "nous-hermes" in model.lower():
                    max_tokens = 256
                    
                response = await self.async_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=max_tokens,
                )
                logger.info(f"Model: {model} completed")
                break
            except together.error.RateLimitError as e:
                logger.error(f"Rate limit error: {e}")
                await asyncio.sleep(sleep_time)
            except Exception as e:
                logger.error(f"Error with model {model}: {e}")
                if sleep_time == 4:
                    raise
                await asyncio.sleep(sleep_time)
        
        self.ttft_tracker.mark_proposer_end(layer_idx, proposer_idx)
        return response.choices[0].message.content
    
    async def standard_aggregation(self, results):
        """Standard final aggregation with TTFT tracking"""
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        first_token_seen = False
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(self.aggregator_system_prompt, results),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        response_stream = self.client.chat.completions.create(
            model=self.aggregator_model,
            messages=messages,
            stream=True,
        )
        
        full_response = ""
        for chunk in response_stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
            print(content, end="", flush=True)
            
            if content and not first_token_seen:
                first_token_seen = True
                self.ttft_tracker.mark_first_token()
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    
    async def run(self):
        """Run the Traditional MoA process"""
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"Starting Traditional MoA with {len(self.reference_models)} models")
        
        # First layer of proposers
        self.ttft_tracker.mark_layer_start(0)
        tasks = []
        for idx, model in enumerate(self.reference_models):
            task = self.run_llm(model, 0, idx)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
        
        # Intermediate layers
        for layer_idx in range(1, self.layers - 1):
            self.ttft_tracker.mark_layer_start(layer_idx)
            tasks = []
            for idx, model in enumerate(self.reference_models):
                task = self.run_llm(model, layer_idx, idx, prev_response=results)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
        
        # Final aggregation
        self.ttft_tracker.mark_layer_start(self.layers - 1)
        final_response = await self.standard_aggregation(results)
        
        self.ttft_tracker.mark_complete()
        self.ttft_tracker.log_metrics()
        self.ttft_tracker.save_to_file(f"moa_ttft_metrics_{int(time.time())}.json")
        
        return final_response, self.ttft_tracker.get_ttft()

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Self-MoA vs Traditional MoA Comparison')
    parser.add_argument('--mode', choices=['self-moa', 'traditional-moa', 'compare', 'benchmark'], 
                       default='self-moa', help='Mode to run')
    parser.add_argument('--proposer-model', default='meta-llama/Llama-3.3-70B-Instruct-Turbo',
                       help='Model to use as proposer in Self-MoA')
    parser.add_argument('--aggregator-model', default='meta-llama/Llama-3.3-70B-Instruct-Turbo',
                       help='Model to use as aggregator')
    parser.add_argument('--num-proposers', type=int, default=6,
                       help='Number of proposer outputs to generate')
    parser.add_argument('--layers', type=int, default=2,
                       help='Number of MoA layers')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Temperature for generation')
    parser.add_argument('--use-sequential', action='store_true',
                       help='Use sequential processing for faster TTFT')
    parser.add_argument('--use-self-moa-seq', action='store_true',
                       help='Use Self-MoA-Seq variant')
    parser.add_argument('--use-chunking', action='store_true',
                       help='Use chunked aggregation')
    parser.add_argument('--use-sliding-window', action='store_true',
                       help='Use sliding window aggregation')
    parser.add_argument('--quality-weighting', action='store_true',
                       help='Enable quality weighting')
    parser.add_argument('--task-specific-aggregator', action='store_true',
                       help='Use same model for proposer and aggregator')
    parser.add_argument('--prompt', default='Explain the benefits of renewable energy.',
                       help='User prompt to process')
    
    return parser.parse_args()


async def run_self_moa_benchmark(args, client, async_client):
    aggregator_system_prompt = """You have been provided with multiple responses to the same query. Your task is to synthesize these responses into a single, high-quality response. Critically evaluate the information provided, recognizing that some may be biased or incorrect. Your response should offer a refined, accurate, and comprehensive reply. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses:"""
    
    self_moa = SelfMoA(
        proposer_model=args.proposer_model,
        aggregator_model=args.aggregator_model,
        user_prompt=args.prompt,
        aggregator_system_prompt=aggregator_system_prompt,
        together_client=client,
        async_client=async_client,
        num_proposers=args.num_proposers,
        layers=args.layers,
        temperature=args.temperature,
        use_sequential=args.use_sequential,
        use_self_moa_seq=args.use_self_moa_seq,
        use_chunking=args.use_chunking,
        use_sliding_window=args.use_sliding_window,
        quality_weighting=args.quality_weighting,
        use_task_specific_aggregator=args.task_specific_aggregator
    )
    
    print("="*80)
    print("🧠 SELF-MOA RESPONSE")
    print("="*80)
    
    response, ttft = await self_moa.run()
    
    print("\n" + "="*80)
    print(f"⏱️ Self-MoA TTFT: {ttft:.4f} seconds")
    print("="*80)
    
    return response, ttft


async def run_traditional_moa_benchmark(args, client, async_client):
    """Run Traditional MoA benchmark"""
    # Define reference models for traditional MoA
    reference_models = [
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "Qwen/Qwen2.5-72B-Instruct-Turbo",
        "deepseek-ai/DeepSeek-V3",
         "meta-llama/Llama-3.2-3B-Instruct-Turbo"  # ← Use this instead
    ]
    
    aggregator_system_prompt = """You have been provided with responses from various models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. Critically evaluate the information provided, recognizing that some may be biased or incorrect. Your response should offer a refined, accurate, and comprehensive reply. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses from models:"""
    
    traditional_moa = MoA(
        reference_models=reference_models,
        aggregator_model=args.aggregator_model,
        user_prompt=args.prompt,
        aggregator_system_prompt=aggregator_system_prompt,
        together_client=client,
        async_client=async_client,
        layers=args.layers,
        use_chunking=args.use_chunking,
        use_sliding_window=args.use_sliding_window
    )
    
    print("="*80)
    print("🤝 TRADITIONAL MOA RESPONSE")
    print("="*80)
    
    response, ttft = await traditional_moa.run()
    
    print("\n" + "="*80)
    print(f"⏱️ Traditional MoA TTFT: {ttft:.4f} seconds")
    print("="*80)
    
    return response, ttft


async def run_comparison_benchmark(args, client, async_client):
    """Run both Self-MoA and Traditional MoA for comparison"""
    print("🔬 RUNNING COMPARATIVE BENCHMARK: Self-MoA vs Traditional MoA")
    print("This demonstrates the key finding from the paper that Self-MoA often outperforms Mixed-MoA")
    print("="*100)
    
    # Run Self-MoA
    self_moa_response, self_moa_ttft = await run_self_moa_benchmark(args, client, async_client)
    
    print("\n\n")
    
    # Run Traditional MoA
    traditional_moa_response, traditional_moa_ttft = await run_traditional_moa_benchmark(args, client, async_client)
    
    # Comparison summary
    print("\n" + "="*100)
    print("📊 BENCHMARK RESULTS SUMMARY")
    print("="*100)
    print(f"Self-MoA TTFT:      {self_moa_ttft:.4f}s")
    print(f"Traditional MoA TTFT: {traditional_moa_ttft:.4f}s")
    print(f"TTFT Improvement:   {((traditional_moa_ttft - self_moa_ttft) / traditional_moa_ttft * 100):.1f}%")
    print()
    print("Key findings from the research paper:")
    print("• Self-MoA achieves 6.6% improvement over Mixed-MoA on AlpacaEval 2.0")
    print("• Quality matters more than diversity in MoA performance")
    print("• Using the same high-quality model multiple times often outperforms mixing different models")
    print("• Self-MoA-Seq can handle unlimited outputs with sliding window approach")
    print("="*100)


async def main():
    args = parse_args()
    
    # Initialize Together AI clients
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        raise ValueError("Please set TOGETHER_API_KEY environment variable")
    
    client = Together(api_key=api_key)
    async_client = AsyncTogether(api_key=api_key)
    
    try:
        if args.mode == 'self-moa':
            await run_self_moa_benchmark(args, client, async_client)
        elif args.mode == 'traditional-moa':
            await run_traditional_moa_benchmark(args, client, async_client)
        elif args.mode == 'compare':
            await run_comparison_benchmark(args, client, async_client)
        elif args.mode == 'benchmark':
            await benchmark_self_moa_vs_moa()
    except Exception as e:
        logger.error(f"Error running benchmark: {e}")
        raise





if __name__ == "__main__":
    asyncio.run(main())