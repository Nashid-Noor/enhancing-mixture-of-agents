#!/usr/bin/env python3


import asyncio
import os
import time
import json
import logging
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime

# Import the existing TTFT tracker
from self_moa_integration_ttft import TTFTTracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('ollama_moa')

class OllamaClient:
    """Simple Ollama client for API calls"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip('/')
        
    def _make_request(self, endpoint: str, data: Dict) -> Dict:
        """Make synchronous request to Ollama API"""
        url = f"{self.base_url}{endpoint}"
        try:
            response = requests.post(url, json=data, timeout=900)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {e}")
            raise
    
    async def _make_async_request(self, endpoint: str, data: Dict) -> Dict:
        """Make asynchronous request to Ollama API"""
        # Simple async wrapper around sync request
        # In production, you'd use aiohttp
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._make_request, endpoint, data)
    
    def chat(self, model: str, messages: List[Dict], **kwargs) -> Dict:
        """Synchronous chat completion"""
        data = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": self._convert_options(kwargs)
        }
        return self._make_request("/api/chat", data)
    
    async def chat_async(self, model: str, messages: List[Dict], **kwargs) -> Dict:
        """Asynchronous chat completion"""
        data = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": self._convert_options(kwargs)
        }
        return await self._make_async_request("/api/chat", data)
    
    def chat_stream(self, model: str, messages: List[Dict], **kwargs):
        """Streaming chat completion"""
        data = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": self._convert_options(kwargs)
        }
        
        url = f"{self.base_url}/api/chat"
        try:
            response = requests.post(url, json=data, stream=True, timeout=900)
            response.raise_for_status()
            
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    try:
                        chunk = json.loads(line)
                        yield chunk
                    except json.JSONDecodeError:
                        continue
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama streaming error: {e}")
            raise
    
    def _convert_options(self, kwargs: Dict) -> Dict:
        """Convert Together AI style parameters to Ollama options"""
        options = {}
        
        # Parameter mapping
        if 'temperature' in kwargs:
            options['temperature'] = kwargs['temperature']
        if 'max_tokens' in kwargs:
            options['num_predict'] = kwargs['max_tokens']
        if 'top_p' in kwargs:
            options['top_p'] = kwargs['top_p']
        if 'top_k' in kwargs:
            options['top_k'] = kwargs['top_k']
        
        return options
    
    def list_models(self) -> List[str]:
        """List available models"""
        try:
            response = self._make_request("/api/tags", {})
            return [model['name'] for model in response.get('models', [])]
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

class ModelMapper:
    """Maps Together AI model names to Ollama model names"""
    
        
    MODEL_MAPPING = {
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": "llama3.1:8b",       
    "deepseek-ai/DeepSeek-V3": "qwen2.5:14b",                      
    "Qwen/Qwen2.5-72B-Instruct-Turbo": "qwen2.5:14b",
    "Qwen/Qwen2.5-32B-Instruct": "qwen2.5:7b",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "deepseek-coder:6.7b",
    "mistralai/Mixtral-8x7B-Instruct-v0.1": "mistral:7b",
    "microsoft/WizardLM-2-8x22B": "wizardlm2:7b",
    }
    
    @classmethod
    def map_model(cls, together_model: str) -> str:
        return cls.MODEL_MAPPING.get(together_model, "qwen2.5:14b") 
    
    @classmethod
    def get_best_model(cls) -> str:
        return "qwen2.5:14b"  
    
    @classmethod
    def get_available_mappings(cls) -> Dict[str, str]:
        """Get all available model mappings"""
        return cls.MODEL_MAPPING.copy()

class OllamaSelfMoA:
   
    
    def __init__(
        self,
        proposer_model: str,
        aggregator_model: str,
        user_prompt: str,
        aggregator_system_prompt: str,
        ollama_base_url: str = "http://localhost:11434",
        num_proposers: int = 6,
        layers: int = 2,
        temperature: float = 0.7,
        use_sequential: bool = False,
        window_size: int = 6,
        use_chunking: bool = False,
        chunk_size: int = 100,
        use_sliding_window: bool = False,
        use_task_specific_aggregator: bool = True,
        quality_weighting: bool = True,
        use_self_moa_seq: bool = False,
        max_seq_rounds: int = 3
    ):
        # Map Together AI model names to Ollama equivalents
        self.proposer_model = ModelMapper.map_model(proposer_model)
        self.aggregator_model = ModelMapper.map_model(aggregator_model) if not use_task_specific_aggregator else self.proposer_model
        
        self.user_prompt = user_prompt
        self.aggregator_system_prompt = aggregator_system_prompt
        self.client = OllamaClient(ollama_base_url)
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
        
        logger.info(f"Ollama Self-MoA Configuration:")
        logger.info(f"  - Proposer model: {self.proposer_model}")
        logger.info(f"  - Aggregator model: {self.aggregator_model}")
        logger.info(f"  - Ollama URL: {ollama_base_url}")
        logger.info(f"  - Task-specific aggregator: {use_task_specific_aggregator}")
    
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
        """Assess the quality of a response using simple heuristics."""
        if len(response.strip()) < 50:
            return 0.5
        elif any(phrase in response.lower() for phrase in ["i don't know", "unclear", "cannot determine"]):
            return 0.7
        elif len(response.strip()) > 200 and not response.count('.') < 2:
            return 1.0
        else:
            return 0.85
    
    async def run_proposer(self, layer_idx, proposer_idx, prev_response=None, use_different_seed=True):
        """Run a single proposer with Ollama"""
        self.ttft_tracker.mark_proposer_start(layer_idx, proposer_idx)
        
        # Create temperature variation for diversity
        if use_different_seed:
            temp_offset = (proposer_idx - self.num_proposers/2) * 0.05
            current_temp = self.temperature + temp_offset
        else:
            current_temp = self.temperature
        
        current_temp = max(0.1, min(1.2, current_temp))
        
        try:
            if isinstance(prev_response, list) and len(prev_response) > 0 and isinstance(prev_response[0], dict):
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
            
            response = await self.client.chat_async(
                model=self.proposer_model,
                messages=messages,
                temperature=current_temp,
                max_tokens=512,
            )
            
            logger.info(f"Ollama Proposer {proposer_idx} (temp={current_temp:.2f}) completed")
            
        except Exception as e:
            logger.error(f"Error in Ollama proposer {proposer_idx}: {e}")
            raise
        
        self.ttft_tracker.mark_proposer_end(layer_idx, proposer_idx)
        
        response_content = response['message']['content']
        
        if self.quality_weighting:
            quality = await self.assess_response_quality(response_content)
            return {"content": response_content, "quality": quality}
        else:
            return response_content
    
    async def standard_aggregation(self, results):
        """Standard aggregation with TTFT tracking using Ollama"""
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        first_token_seen = False
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(self.aggregator_system_prompt, results),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        full_response = ""
        try:
            # Use streaming for TTFT measurement
            for chunk in self.client.chat_stream(
                model=self.aggregator_model,
                messages=messages
            ):
                if chunk.get('done', False):
                    break
                    
                content = chunk.get('message', {}).get('content', '')
                if content:
                    full_response += content
                    print(content, end="", flush=True)
                    
                    if not first_token_seen:
                        first_token_seen = True
                        self.ttft_tracker.mark_first_token()
        
        except Exception as e:
            logger.error(f"Error in Ollama aggregation: {e}")
            raise
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    
    async def run(self):
        """Run the Ollama Self-MoA process"""
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"Starting Ollama Self-MoA with proposer: {self.proposer_model}")
        logger.info(f"Using aggregator: {self.aggregator_model}")
        
        # First layer: generate multiple responses
        self.ttft_tracker.mark_layer_start(0)
        
        if self.use_sequential:
            # Sequential processing for faster TTFT
            results = []
            tasks = []
            
            for idx in range(self.num_proposers):
                task = asyncio.create_task(self.run_proposer(0, idx, use_different_seed=True))
                tasks.append(task)
            
            # Wait for first result
            completed = 0
            while completed < 1:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    result = await task
                    results.append(result)
                    tasks.remove(task)
                    completed += 1
            
            # Get remaining results
            if tasks:
                remaining_results = await asyncio.gather(*tasks, return_exceptions=True)
                for r in remaining_results:
                    if not isinstance(r, Exception):
                        results.append(r)
        else:
            # Standard parallel processing
            tasks = []
            for idx in range(self.num_proposers):
                task = self.run_proposer(0, idx, use_different_seed=True)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
        
        logger.info(f"Layer 0 completed with {len(results)} proposer responses")
        
        # Intermediate layers
        for layer_idx in range(1, self.layers - 1):
            self.ttft_tracker.mark_layer_start(layer_idx)
            tasks = []
            for idx in range(self.num_proposers):
                task = self.run_proposer(layer_idx, idx, prev_response=results, use_different_seed=True)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
            logger.info(f"Layer {layer_idx} completed")
        
        # Final aggregation
        self.ttft_tracker.mark_layer_start(self.layers - 1)
        final_response = await self.standard_aggregation(results)
        
        # Mark completion
        self.ttft_tracker.mark_complete()
        self.ttft_tracker.log_metrics()
        
        return final_response, self.ttft_tracker.get_ttft()

class OllamaMoA:
   
    
    def __init__(
        self,
        reference_models: List[str],
        aggregator_model: str,
        user_prompt: str,
        aggregator_system_prompt: str,
        ollama_base_url: str = "http://localhost:11434",
        layers: int = 3,
        use_chunking: bool = False,
        chunk_size: int = 100,
        use_sliding_window: bool = False,
        window_size: int = 4
    ):
        # Map all model names to Ollama equivalents
        self.reference_models = [ModelMapper.map_model(model) for model in reference_models]
        self.aggregator_model = ModelMapper.map_model(aggregator_model)
        
        self.user_prompt = user_prompt
        self.aggregator_system_prompt = aggregator_system_prompt
        self.client = OllamaClient(ollama_base_url)
        self.layers = layers
        self.use_chunking = use_chunking
        self.chunk_size = chunk_size
        self.use_sliding_window = use_sliding_window
        self.window_size = window_size
        
        # Initialize TTFT tracker
        self.ttft_tracker = TTFTTracker()
        
        logger.info(f"Ollama Traditional MoA Configuration:")
        logger.info(f"  - Reference models: {self.reference_models}")
        logger.info(f"  - Aggregator model: {self.aggregator_model}")
        logger.info(f"  - Ollama URL: {ollama_base_url}")
    
    def get_final_system_prompt(self, system_prompt, results):
        """Construct a system prompt that includes the previous responses to synthesize."""
        return (
            system_prompt
            + "\n"
            + "\n".join([f"{i+1}. {str(element)}" for i, element in enumerate(results)])
        )
    
    async def run_llm(self, model, layer_idx, proposer_idx, prev_response=None):
        """Run a single LLM call with Ollama"""
        self.ttft_tracker.mark_proposer_start(layer_idx, proposer_idx)
        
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
            
            response = await self.client.chat_async(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=512,
            )
            
            logger.info(f"Ollama Model: {model} completed")
            
        except Exception as e:
            logger.error(f"Error with Ollama model {model}: {e}")
            raise
        
        self.ttft_tracker.mark_proposer_end(layer_idx, proposer_idx)
        return response['message']['content']
    
    async def standard_aggregation(self, results):
        """Standard final aggregation with TTFT tracking using Ollama"""
        self.ttft_tracker.mark_aggregator_start(self.layers - 1)
        first_token_seen = False
        
        messages = [
            {
                "role": "system",
                "content": self.get_final_system_prompt(self.aggregator_system_prompt, results),
            },
            {"role": "user", "content": self.user_prompt},
        ]
        
        full_response = ""
        try:
            for chunk in self.client.chat_stream(
                model=self.aggregator_model,
                messages=messages
            ):
                if chunk.get('done', False):
                    break
                    
                content = chunk.get('message', {}).get('content', '')
                if content:
                    full_response += content
                    print(content, end="", flush=True)
                    
                    if not first_token_seen:
                        first_token_seen = True
                        self.ttft_tracker.mark_first_token()
        
        except Exception as e:
            logger.error(f"Error in Ollama aggregation: {e}")
            raise
        
        self.ttft_tracker.mark_aggregator_end(self.layers - 1)
        return full_response
    
    async def run(self):
        """Run the Ollama Traditional MoA process"""
        self.ttft_tracker.reset()
        self.ttft_tracker.start()
        
        logger.info(f"Starting Ollama Traditional MoA with {len(self.reference_models)} models")
        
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
        
        return final_response, self.ttft_tracker.get_ttft()

# Utility functions for easy provider switching
def create_self_moa(provider="together", **kwargs):
    if provider.lower() == "ollama":
        from ollama_integration import OllamaSelfMoA
        return OllamaSelfMoA(**kwargs)
    else:  
        from self_moa_integration_ttft import SelfMoA
        together_kwargs = {k: v for k, v in kwargs.items() 
                          if k not in ['ollama_base_url']}
        return SelfMoA(**together_kwargs)

def create_moa(provider="together", **kwargs):
    """Factory function to create Traditional MoA with provider choice"""
    if provider.lower() == "ollama":
        from ollama_integration import OllamaMoA
        return OllamaMoA(**kwargs)
    else:  # together
        from self_moa_integration_ttft import MoA
        together_kwargs = {k: v for k, v in kwargs.items() 
                          if k not in ['ollama_base_url']}
        
        # Add Together AI clients
        from together import Together, AsyncTogether
        api_key = os.environ.get("TOGETHER_API_KEY")
        together_kwargs['together_client'] = Together(api_key=api_key)
        together_kwargs['async_client'] = AsyncTogether(api_key=api_key)
        
        return MoA(**together_kwargs)

# Example usage and testing
async def test_ollama_integration():
    """Test function to verify Ollama integration works"""
    logger.info("Testing Ollama integration...")
    
    user_prompt = "Analyze the geopolitical implications of renewable energy transition on global supply chains, considering economic, environmental, and social factors. Provide a comprehensive assessment that includes: 1) Current state analysis of major renewable technologies and their supply chain dependencies, 2) Geopolitical shifts resulting from reduced fossil fuel dependence, 3) Economic impacts on traditional energy-exporting nations, 4) Social implications for affected communities, 5) Strategic recommendations for policymakers to manage this transition while maintaining international stability. Support your analysis with specific examples and cite relevant economic theories."
    system_prompt = """You have been provided with multiple responses to the user's question. Your task is to synthesize these responses into a single, comprehensive, and high-quality answer."""
    
    try:
        # Test Ollama Self-MoA
        ollama_self_moa = OllamaSelfMoA(
            proposer_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",  
            aggregator_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
            user_prompt=user_prompt,
            aggregator_system_prompt=system_prompt,
            num_proposers=3,
            layers=2
        )
        
        logger.info("Running Ollama Self-MoA test...")
        response, ttft = await ollama_self_moa.run()
        
        logger.info(f"Ollama Self-MoA test completed!")
        logger.info(f"TTFT: {ttft:.4f} seconds")
        logger.info(f"Response length: {len(response)} characters")
        
        return True
        
    except Exception as e:
        logger.error(f" Ollama integration test failed: {e}")
        return False

if __name__ == "__main__":
    # Test the integration
    asyncio.run(test_ollama_integration())